"""Sentinel Vision email alerts.

Providers
---------
* Brevo Transactional Email API  (best with an authenticated domain)
* Gmail SMTP                      (works without a domain, App Password required)

Provider selection (EMAIL_PROVIDER = auto | brevo | gmail, default auto):
  auto -> if the configured sender is a free-mail address (gmail.com, outlook.com ...),
          Gmail SMTP is tried first because Brevo cannot send "as" Gmail without
          failing DMARC (=> spam). Otherwise Brevo is tried first.
  If the first provider fails, the other configured one is used as a fallback.

Settings (environment variable OR Streamlit secret, lowercase name):
  BREVO_API_KEY, BREVO_SENDER_EMAIL, BREVO_SENDER_NAME, BREVO_REPLY_TO_EMAIL
  GMAIL_ADDRESS, GMAIL_APP_PASSWORD
  EMAIL_PROVIDER
"""
from __future__ import annotations

import base64
import html
import json
import mimetypes
import os
import re
import smtplib
import ssl
import urllib.error
import urllib.request
from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid

BREVO_URL = "https://api.brevo.com/v3/smtp/email"
GMAIL_HOST, GMAIL_PORT = "smtp.gmail.com", 587
PROJECT_NAME = "Sentinel Vision"

EMAIL_RE = re.compile(
    r"^[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
    r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+$",
    re.I,
)
FREE_MAIL_DOMAINS = {
    "gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com",
    "yahoo.com", "ymail.com", "icloud.com", "me.com", "aol.com", "proton.me",
    "protonmail.com",
}
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\uFE0F\u200d]+"
)


# --------------------------------------------------------------------------- settings
def _setting(env_name, secret_name, default=""):
    value = os.getenv(env_name, "")
    if value:
        return value.strip()
    try:
        import streamlit as st
        for key in (secret_name, env_name):
            try:
                value = st.secrets.get(key, "")
            except Exception:
                value = ""
            if value:
                return str(value).strip()
    except Exception:
        pass
    return default


def get_credentials():
    """Brevo credentials: (sender_email, api_key). Kept for backward compatibility."""
    return (_setting("BREVO_SENDER_EMAIL", "brevo_sender_email"),
            _setting("BREVO_API_KEY", "brevo_api_key"))


def get_sender_name():
    return _setting("BREVO_SENDER_NAME", "brevo_sender_name", PROJECT_NAME)


def get_reply_to_email():
    """Mailbox that should receive replies to Sentinel notifications."""
    sender, _ = get_credentials()
    return _setting("BREVO_REPLY_TO_EMAIL", "brevo_reply_to_email",
                    sender or _setting("GMAIL_ADDRESS", "gmail_address"))


def get_dashboard_url():
    """Public URL of the Streamlit dashboard (secret: dashboard_url / env: DASHBOARD_URL)."""
    url = _setting("DASHBOARD_URL", "dashboard_url")
    return url if url.lower().startswith(("http://", "https://")) else ""


def get_gmail_credentials():
    """Gmail SMTP credentials: (address, app_password)."""
    address = _setting("GMAIL_ADDRESS", "gmail_address")
    if not address:
        sender, _ = get_credentials()
        if _domain(sender) in {"gmail.com", "googlemail.com"}:
            address = sender
    password = _setting("GMAIL_APP_PASSWORD", "gmail_app_password").replace(" ", "")
    return address, password


def _domain(address):
    return address.rsplit("@", 1)[-1].lower() if "@" in (address or "") else ""


def _providers():
    """Ordered list of configured providers to try."""
    pref = _setting("EMAIL_PROVIDER", "email_provider", "auto").lower()
    brevo_ok = all(get_credentials())
    gmail_ok = all(get_gmail_credentials())
    if pref == "brevo":
        order = ["brevo"]
    elif pref == "gmail":
        order = ["gmail"]
    else:
        sender, _ = get_credentials()
        order = ["gmail", "brevo"] if _domain(sender) in FREE_MAIL_DOMAINS or not sender \
            else ["brevo", "gmail"]
    ok = {"brevo": brevo_ok, "gmail": gmail_ok}
    return [p for p in order if ok[p]]


def is_configured():
    """True when at least one provider (Brevo or Gmail SMTP) is fully configured."""
    return bool(_providers())


def provider_status():
    """Small helper for a Streamlit settings page."""
    sender, _ = get_credentials()
    warning = ""
    if _domain(sender) in FREE_MAIL_DOMAINS:
        warning = ("Brevo sender is a free-mail address; Brevo mail will likely land in spam. "
                   "Use Gmail SMTP or an authenticated domain.")
    return {"brevo_configured": all(get_credentials()),
            "gmail_configured": all(get_gmail_credentials()),
            "order": _providers(), "warning": warning}


# --------------------------------------------------------------------------- recipients
def parse_recipients(value):
    """Extract valid email addresses from plain text or copied Markdown/mailto links."""
    raw = html.unescape(str(value or "")).strip()
    if not raw:
        return [], []

    address_pattern = re.compile(
        r"[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
        r"[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
        r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+",
        re.I,
    )
    valid = []
    for address in address_pattern.findall(raw):
        address = address.strip(".,;:<>\"'()[]{}")
        if EMAIL_RE.fullmatch(address):
            valid.append(address)
    if valid:
        return list(dict.fromkeys(valid)), []

    invalid = [part for part in re.split(r"[;,\s]+", raw) if part]
    return [], invalid


# Dataset identity accents are separate from alert-severity colors.
_DATASET_EMAIL_THEMES = {
    "pump": {
        "accent": "#55C6E3",
        "soft": "#EAF8FC",
        "label": "WATER PUMP DATASET",
        "icon": "💧",
        "signature": "WATER SYSTEMS / FLUID MONITORING",
    },
    "metro": {
        "accent": "#9A6848",
        "soft": "#F5EEE8",
        "label": "METRO AIR COMPRESSOR DATASET",
        "icon": "🚆",
        "signature": "METRO APU / COMPRESSED AIR MONITORING",
    },
    "iot": {
        "accent": "#4B9562",
        "soft": "#EDF6EF",
        "label": "HYDROPONICS DATASET",
        "icon": "🌱",
        "signature": "SMART FARM / WATER & CLIMATE MONITORING",
    },
    "generic": {
        "accent": "#64748B",
        "soft": "#F1F5F9",
        "label": "GENERIC SENSOR DATASET",
        "icon": "◈",
        "signature": "CUSTOM SENSOR / INDUSTRIAL MONITORING",
    },
}


# --------------------------------------------------------------------------- content
def _safe(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return html.escape(str(value))


def clean_subject(subject, max_len=150):
    """Make a subject spam-filter friendly: no emoji, no shouting, no !!!, no newlines."""
    s = _EMOJI_RE.sub("", str(subject or ""))
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"([!?.])\1+", r"\1", s)
    s = s.replace("!", "")
    letters = [c for c in s if c.isalpha()]
    if len(letters) > 8 and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        s = s.capitalize()
    return (s or f"[{PROJECT_NAME}] Notification")[:max_len]


def build_subject(selected_row=None, system_label=""):
    """Calm, informative subject line, e.g. '[Sentinel Vision] Critical - Compressor 1 - Window 42'."""
    row = selected_row or {}
    status = str(row.get("status", "Alert")).strip().capitalize()
    machine = row.get("machine_id") or row.get("equipment_id") or system_label or "Equipment"
    parts = [f"[{PROJECT_NAME}] {status}", str(machine)]
    if row.get("window_id") is not None:
        parts.append(f"Window {row.get('window_id')}")
    return clean_subject(" - ".join(parts))


def _format_rul(minutes):
    """98 -> '98 minutes'; 300 -> '5 hours' (switches to hours from 120 minutes)."""
    try:
        m = float(minutes)
    except (TypeError, ValueError):
        return "—"
    if m != m:  # NaN
        return "—"
    if m >= 120:
        h = m / 60
        return f"{h:.1f}".rstrip("0").rstrip(".") + " hours"
    return f"{round(m)} minutes"


def build_message(system_label, rows, sop, selected_row, accent="#287a3d",
                  rul_unit=None, profile=None, dashboard_url=None,
                  dataset_context=None, sensor_label=None, alert_summary=None,
                  dataset_profile=None):
    """Build (text_body, html_body) for the maintenance-team alert.

    selected_row keys used: status, window_id, culprit_sensor, current_value,
    contribution_score, estimated_rul_minutes.  `rul_unit` and `profile` are accepted
    for backward compatibility and are not used (RUL unit is chosen automatically).
    """
    rows, selected_row, sop = rows or [], selected_row or {}, sop or {}
    status = str(selected_row.get("status", "Alert")).upper()
    color = "#c0392b" if status == "CRITICAL" else "#d97706" if status == "WARNING" else (accent or "#287a3d")
    url = dashboard_url if dashboard_url is not None else get_dashboard_url()
    url = url if str(url).lower().startswith(("http://", "https://")) else ""

    sensor = selected_row.get("culprit_sensor")
    reading = selected_row.get("current_value")
    contribution = selected_row.get("contribution_score")
    rul = _format_rul(selected_row.get("estimated_rul_minutes"))
    if rul == "—":   # the pipeline gave no RUL for this window: say why instead of a bare dash
        rul = ("No degradation trend detected" if str(selected_row.get("rul_status", "")) == "Not Degrading"
               else "Not available")
    window = selected_row.get("window_id")
    context = f"{system_label}" + (f" · Window {window}" if window is not None else "")
    steps = [str(x) for x in (sop.get("steps", []) or [])]
    shown, hidden = steps[:3], max(len(steps) - 3, 0)
    sop_title = str(sop.get("title", "")).strip()
    n_flagged = len(rows)

    intro = ("Sentinel Predictive Monitoring System has detected an abnormal condition "
             "that requires your attention.")
    sop_intro = str(sop.get("intro") or "Based on the detected condition, please follow these Standard Operating "
                    "Procedures:")
    no_steps = str(sop.get("empty") or "No matching SOP found.")
    dash_intro = "View detailed sensor readings, anomaly analysis, and machine health status:"
    closing = ["This is an automated alert generated by Sentinel AI-Powered Predictive Monitoring System.",
               "Please take the recommended actions to prevent potential machine failure."]
    receiving = (f"You are receiving this message because this address is registered for "
                 f"{PROJECT_NAME} equipment monitoring alerts.")

    # ---- plain text
    t = ["Dear Maintenance Team,", "", intro, f"({context})", "",
         "1. Culprit Sensor",
         f"* Sensor Name: {sensor if sensor is not None else '—'}",
         f"* Current Reading: {reading if reading is not None else '—'}",
         f"* Anomaly Contribution: {contribution if contribution is not None else '—'}", "",
         "2. Remaining Useful Life (RUL)",
         f"* Estimated RUL: {rul}",
         f"* Risk Level: {status}"]
    if n_flagged > 1:
        t.append(f"* Windows flagged in this dataset: {n_flagged} (the most severe is reported above)")
    t += ["", "3. Recommended SOP Solutions", sop_intro]
    if sop_title:
        t.append(sop_title)
    t += [f"{i}. {x}" for i, x in enumerate(shown, 1)] or [no_steps]
    if hidden:
        t.append(f"(+{hidden} more step(s) in the dashboard)")
    if sop.get("safety_note"):
        t += ["", f"Safety note: {sop['safety_note']}"]
    if url:
        t += ["", "4. Sentinel Monitoring Dashboard", dash_intro, f"Dashboard Link: {url}"]
    t += [""] + closing + ["", "--", receiving]
    text_body = "\n".join(t)

    # ---- HTML: Dataset Signature visual identity, while retaining this
    # mailer's original alert fields, SOP content, safety note and dashboard link.
    e = html.escape
    dataset_theme = _DATASET_EMAIL_THEMES.get(
        str(dataset_profile or "generic").strip().lower(),
        _DATASET_EMAIL_THEMES["generic"],
    )
    dataset_accent = dataset_theme["accent"]
    dataset_tint = dataset_theme["soft"]
    dataset_badge = dataset_theme["label"]
    dataset_icon = dataset_theme["icon"]
    dataset_signature = dataset_theme["signature"]

    critical = status == "CRITICAL"
    warning = status == "WARNING"
    severity_ink = "#B42318" if critical else "#B45309" if warning else "#237A43"
    severity_soft = "#FEE4E2" if critical else "#FEF0C7" if warning else "#DCFCE7"
    severity_title = (
        "CRITICAL FAULT DETECTED" if critical
        else "WARNING CONDITION DETECTED" if warning
        else "MACHINE STATUS REPORT"
    )

    metrics = [
        ("Sensor name", sensor),
        ("Current reading", reading),
        ("Anomaly contribution", contribution),
        ("Estimated RUL", rul),
        ("Risk level", status),
    ]
    if n_flagged > 1:
        metrics.append(("Windows flagged in this dataset", n_flagged))

    td = "padding:11px 14px;border-bottom:1px solid #E8EDF2;"
    metrics_html = "".join(
        f"<tr><td style='{td}color:#64748B;width:42%'>{e(label)}</td>"
        f"<td style='{td}font-weight:600;color:#17212B'>{_safe(value)}</td></tr>"
        for label, value in metrics
    )

    sop_html = "".join(
        f"<li style='margin:0 0 8px;line-height:1.6'>{e(step)}</li>"
        for step in shown
    ) or f"<li style='line-height:1.6'>{e(no_steps)}</li>"
    more_html = (
        f"<p style='margin:8px 0 0;color:#64748B;font-size:13px'>"
        f"(+{hidden} more step(s) in the dashboard)</p>"
    ) if hidden else ""
    safety_html = (
        f"<div style='margin:16px 0 0;padding:13px 15px;background:#FFF8E8;"
        f"border-left:4px solid #D97706;border-radius:6px;line-height:1.6'>"
        f"<strong>Safety note:</strong> {e(str(sop['safety_note']))}</div>"
    ) if sop.get("safety_note") else ""

    flagged_rows_html = ""
    if n_flagged > 1:
        headers = ("Window", "Risk level", "Sensor", "Current reading", "RUL")
        keys = ("window_id", "status", "culprit_sensor", "current_value",
                "estimated_rul_minutes")
        th = ("padding:9px 8px;text-align:left;background:#F1F5F9;"
              "border-bottom:1px solid #E2E8F0;font-size:12px;color:#475569")
        tdc = "padding:9px 8px;border-bottom:1px solid #E8EDF2;font-size:12px"
        rows_html = "".join(
            "<tr>" + "".join(
                f"<td style='{tdc}'>{_safe(row.get(key))}</td>" for key in keys
            ) + "</tr>"
            for row in rows
        )
        flagged_rows_html = (
            "<h3 style='margin:26px 0 10px;font-size:16px;color:#17212B'>"
            "Affected alert windows</h3>"
            "<div style='width:100%;overflow-x:auto'><table "
            "style='width:100%;border-collapse:collapse'>"
            "<tr>" + "".join(f"<th style='{th}'>{e(header)}</th>" for header in headers)
            + "</tr>" + rows_html + "</table></div>"
        )

    dashboard_html = ""
    if url:
        safe_url = e(url, quote=True)
        dashboard_html = (
            f"<div style='margin-top:26px;padding:17px 18px;background:{dataset_tint};"
            f"border:1px solid {dataset_accent};border-radius:8px'>"
            f"<div style='font-weight:700;color:#17212B;margin-bottom:6px'>"
            f"Sentinel Monitoring Dashboard</div>"
            f"<p style='margin:0 0 13px;line-height:1.55;color:#475569'>"
            f"{e(dash_intro)}</p>"
            f"<a href='{safe_url}' style='display:inline-block;background:{dataset_accent};"
            f"color:#FFFFFF;text-decoration:none;padding:11px 16px;border-radius:7px;"
            f"font-weight:700'>Open Sentinel Dashboard</a></div>"
        )

    html_body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(severity_title)}</title></head>
<body style="margin:0;padding:0;background:#F1F4F6;font-family:Arial,Helvetica,sans-serif;color:#17212B">
<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="100%" style="border-collapse:collapse;background:#F1F4F6">
<tr><td align="center" style="padding:28px 12px">
<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="760" style="width:100%;max-width:760px;border-collapse:separate;border-spacing:0;background:#FFFFFF;border:1px solid #E3E8EC;border-radius:14px;overflow:hidden">
<tr><td height="7" style="height:7px;line-height:7px;font-size:0;background:{dataset_accent}">&nbsp;</td></tr>
<tr><td style="padding:24px 28px 22px;background:#FFFFFF;border-bottom:1px solid #E9EEF2">
<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="100%" style="border-collapse:collapse">
<tr>
<td align="left" valign="middle" style="font-size:11px;letter-spacing:1.8px;font-weight:700;color:#647383">SENTINEL VISION&nbsp;&nbsp; / &nbsp;&nbsp;PREDICTIVE MONITORING</td>
<td align="right" valign="middle"><span style="display:inline-block;background:{severity_soft};color:{severity_ink};padding:7px 10px;border-radius:20px;font-size:10px;font-weight:700;letter-spacing:.7px">{e(status)} ALERT</span></td>
</tr></table>
<table role="presentation" cellpadding="0" cellspacing="0" border="0" style="margin-top:22px;border-collapse:collapse"><tr>
<td width="62" valign="middle" style="width:62px;padding-right:15px">
<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="56" height="56" style="width:56px;height:56px;border-collapse:separate;background:{dataset_tint};border:1px solid {dataset_accent};border-radius:12px"><tr><td align="center" valign="middle" style="font-size:28px;line-height:56px;color:{dataset_accent}">{dataset_icon}</td></tr></table>
</td>
<td valign="middle">
<div style="font-size:10px;line-height:1.4;letter-spacing:1.4px;font-weight:700;color:{dataset_accent}">{e(dataset_signature)}</div>
<div style="margin-top:5px;font-size:22px;line-height:1.25;font-weight:700;color:#17212B">{e(system_label)}</div>
<div style="margin-top:5px;font-size:12px;line-height:1.5;color:#667585">{e(context)}</div>
</td></tr></table>
<table role="presentation" cellpadding="0" cellspacing="0" border="0" style="margin-top:18px;border-collapse:collapse"><tr><td style="background:{dataset_tint};border:1px solid {dataset_accent};padding:7px 11px;border-radius:5px;color:{dataset_accent};font-size:10px;font-weight:700;letter-spacing:.8px">{e(dataset_badge)}</td></tr></table>
<div style="margin-top:20px;padding-left:12px;border-left:4px solid {color};font-size:18px;line-height:1.3;font-weight:800;color:{severity_ink}">{e(severity_title)}</div>
</td></tr>
<tr><td style="background:#FFFFFF;padding:25px 28px 28px;border-top:4px solid {dataset_tint}">
<p style="margin:0 0 10px;line-height:1.65;color:#344054">Dear Maintenance Team,</p>
<p style="margin:0 0 18px;line-height:1.65;color:#344054">{e(intro)}</p>
<h3 style="margin:22px 0 9px;font-size:16px;color:#17212B">Alert overview</h3>
<table style="width:100%;border-collapse:collapse;font-size:14px">{metrics_html}</table>
<h3 style="margin:26px 0 8px;font-size:16px;color:#17212B">Recommended SOP Solutions</h3>
<p style="margin:0 0 10px;line-height:1.6;color:#475569">{e(sop_intro)}</p>
{f"<h4 style='margin:0 0 9px;font-size:15px;color:#273746'>{e(sop_title)}</h4>" if sop_title else ""}
<ol style="padding-left:22px;line-height:1.6;margin:0;color:#344054">{sop_html}</ol>
{more_html}
{safety_html}
{flagged_rows_html}
{dashboard_html}
<p style="margin:28px 0 4px;padding-top:16px;border-top:1px solid #E8EDF1;line-height:1.6;color:#526171">{e(closing[0])}<br>{e(closing[1])}</p>
<p style="margin:12px 0 0;color:#73808C;font-size:12px;line-height:1.55">{e(receiving)}</p>
</td></tr>
<tr><td style="padding:13px 20px;background:{dataset_tint};text-align:center;color:{dataset_accent};font-size:10px;letter-spacing:1px;font-weight:700">{e(dataset_badge)} &nbsp;&middot;&nbsp; {e(PROJECT_NAME)}</td></tr>
</table></td></tr></table></body></html>"""
    return text_body, html_body


# --------------------------------------------------------------------------- providers
def _normalize_attachments(attachments):
    files = []
    for item in attachments or []:
        try:
            filename, content = item
            if content:
                files.append((str(filename), bytes(content)))
        except Exception:
            pass
    return files


def _send_brevo(recipients, subject, text_body, html_body, files):
    sender, api_key = get_credentials()
    reply_to = get_reply_to_email()
    payload = {
        "sender": {"name": get_sender_name(), "email": sender},
        # The recipient has not opted in to contact-level tracking.
        "to": [{"email": x, "contactPixelTrackingConsent": False} for x in recipients],
        "subject": subject,
        "textContent": text_body,
        "htmlContent": html_body,
        "headers": {"X-Mailer": PROJECT_NAME},
        "tags": ["sentinel-alert"],
    }
    if reply_to and EMAIL_RE.fullmatch(reply_to):
        payload["replyTo"] = {"email": reply_to, "name": get_sender_name()}
        payload["headers"]["List-Unsubscribe"] = f"<mailto:{reply_to}?subject=unsubscribe>"
    if files:
        payload["attachment"] = [{"name": n, "content": base64.b64encode(c).decode("ascii")}
                                 for n, c in files]
    req = urllib.request.Request(
        BREVO_URL, data=json.dumps(payload).encode(),
        headers={"accept": "application/json", "api-key": api_key,
                 "content-type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=25) as response:
            result = json.loads(response.read().decode() or "{}")
            mid = result.get("messageId")
            return True, "Email accepted by Brevo for delivery" + (f" (ID: {mid})" if mid else "") + "."
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(detail)
            detail = parsed.get("message") or parsed.get("code") or detail
        except Exception:
            pass
        return False, f"Brevo rejected the email (HTTP {exc.code}): {str(detail)[:500]}"
    except Exception as exc:
        return False, f"Could not contact Brevo: {exc}"


def _send_gmail(recipients, subject, text_body, html_body, files):
    address, password = get_gmail_credentials()
    reply_to = get_reply_to_email() or address
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = formataddr((get_sender_name(), address))
    msg["To"] = ", ".join(recipients)
    if reply_to and EMAIL_RE.fullmatch(reply_to):
        msg["Reply-To"] = reply_to
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain=_domain(address) or "gmail.com")
    msg["X-Mailer"] = PROJECT_NAME
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")
    for name, content in files:
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        maintype, subtype = ctype.split("/", 1)
        msg.add_attachment(content, maintype=maintype, subtype=subtype, filename=name)
    try:
        with smtplib.SMTP(GMAIL_HOST, GMAIL_PORT, timeout=25) as smtp:
            smtp.ehlo()
            smtp.starttls(context=ssl.create_default_context())
            smtp.ehlo()
            smtp.login(address, password)
            smtp.send_message(msg, from_addr=address, to_addrs=recipients)
        return True, "Email sent through Gmail SMTP."
    except smtplib.SMTPAuthenticationError:
        return False, ("Gmail rejected the login. Use a 16-character App Password "
                       "(2-Step Verification must be enabled), not the normal account password.")
    except smtplib.SMTPRecipientsRefused as exc:
        return False, f"Gmail refused the recipient(s): {', '.join(exc.recipients)}"
    except Exception as exc:
        return False, f"Could not send through Gmail SMTP: {exc}"


_SENDERS = {"brevo": _send_brevo, "gmail": _send_gmail}


def send_alert(recipients, subject, text_body, html_body, attachments=None):
    """Send an alert. Returns (ok: bool, message: str). Tries providers in order."""
    providers = _providers()
    if not providers:
        return False, ("Email is not configured. Set BREVO_API_KEY + BREVO_SENDER_EMAIL, "
                       "or GMAIL_ADDRESS + GMAIL_APP_PASSWORD.")
    valid, invalid = parse_recipients(recipients)
    if invalid or not valid:
        return False, "Invalid recipient address(es): " + ", ".join(invalid or ["no recipient"])

    subject = clean_subject(subject, 180)
    files = _normalize_attachments(attachments)
    errors = []
    for name in providers:
        ok, msg = _SENDERS[name](valid, subject, str(text_body), str(html_body), files)
        if ok:
            note = f" (fallback after: {' | '.join(errors)})" if errors else ""
            return True, msg + note
        errors.append(msg)
    return False, " | ".join(errors)
