from pathlib import Path

SOPS_DATA = {
    "SOP-SUDDEN-FAULT-01.yaml": """sop_id: SOP-SUDDEN-FAULT-01
title: "Verify the measurement chain after an abrupt signal change"
scenario: sudden_fault
when_to_use: >-
  Anomaly window (prediction = 1) whose detected_scenario is sudden_fault, i.e. an abrupt change in the signal. This is
  a measurement-chain verification procedure: it helps check whether the abrupt change comes from the sensor or
  transmitter, its wiring and power, or its connection. It does not identify the root cause of the event. Steps are
  grouped by sensor type: pressure (REF-01, a pressure-transmitter manual), temperature (REF-06, a
  temperature-transmitter manual, and REF-02) and motor current (REF-07, a motor and drive troubleshooting note). Only
  the steps for the type of the culprit sensor apply, plus the steps marked All sensor types. For a sensor whose type is
  unknown (for example Pump sensor_XX) apply nothing until the maintenance owner confirms the type. The current steps
  are measurements on an energized motor circuit; REF-07 states no safety rules, so the site electrical safety procedure
  applies.
steps:
  - "Pressure sensors: Apply a known pressure and compare it with the transmitter's digital pressure reading. If they do not match, a digital trim is needed. [REF-01 §5.3.1, p.56]"
  - "Pressure sensors: Compare the transmitter's reported analog output with the live analog output. If they do not match, an analog output trim is needed. [REF-01 §5.3.1, p.56]"
  - "Pressure sensors: If the milliamp reading is zero: verify the terminal voltage is 10.5 to 42.4 Vdc at the signal terminals, check power-wire polarity and the connection to the signal terminals. [REF-01 §6.2.1, p.69]"
  - "Pressure sensors: If the milliamp reading is erratic: check the power source for adequate voltage and current, check for external electrical interference, verify grounding, and verify the twisted-pair shield is grounded at one end only. [REF-01 §6.2.7, p.70]"
  - "Pressure sensors: If the digital pressure reading is erratic: check for faulty equipment in the pressure line, check whether the transmitter is reacting to equipment switching on and off, and verify damping is set properly for the application. [REF-01 §6.2.6, p.70]"
  - "Pressure sensors: If the transmitter does not respond to pressure changes: check for blocked impulse piping or manifold, confirm the pressure is within the 4 and 20 mA points, and confirm the transmitter is not in alarm, loop test, or multidrop mode. [REF-01 §6.2.4, p.70]"
  - "Pressure sensors: Run an analog loop test to verify the transmitter output and the integrity of the loop. [REF-01 §2.10.2, p.27]"
  - "Pressure sensors: When using a pressure source for a trim, use one that is at least four times more accurate than the transmitter. [REF-01 §5.4.2, pp.60-61]"
  - "Temperature sensors: Check the sensor connections and continuity for an open or shorted sensor. [REF-06 §3.22, pp.145-152]"
  - "Temperature sensors: Check the loop wiring for intermittent shorts, open circuits and multiple grounds, and check for adequate voltage at the transmitter. [REF-06 §3.22, pp.145-152]"
  - "Temperature sensors: Verify the voltage at the transmitter power terminals is within the 12 to 42.4 Vdc input range and that the DC supply ripple is below two percent. [REF-06 §2.7, p.27]"
  - "Temperature sensors: If the transmitter output is at an alarm level, compare it with the alarm limits (low alarm 3.50 to 3.75 mA, high alarm 21.0 to 23.0 mA) to see whether the transmitter has detected a sensor or electronics failure. [REF-06 §2.2.2, p.15]"
  - "Temperature sensors: Check that the sensor and signal wiring shields are grounded as the manual shows; an ungrounded shield can make the transmitter lose communication or go into alarm. [REF-06 §2.8, pp.28-29]"
  - "Temperature sensors: Check whether the change is a brief open-sensor event: Intermittent Sensor Detect is on by default and filters open-sensor conditions shorter than one update, and with it off a false temperature output is possible. [REF-06 §3.11.3, p.105]"
  - "Temperature sensors: Compare the sensor with a NIST-traceable reference thermometer in the same water bath at two temperatures; the sensor must agree within its stated accuracy (for example 0.2 °C), otherwise consult the manufacturer. The source notes this check is not normally done in the field. [REF-02 §5.1, pp.6-7]"
  - "Current sensors: Measure the supply voltage, current and frequency at the motor drive input and compare them with the nominal values. The source gives plus or minus 10 percent for voltage and within 0.5 Hz for frequency, and says current should never exceed the nameplate rating. [REF-07 'What are the nominal voltage, current, and frequency?']"
  - "Current sensors: If the voltage is too low, check whether the local circuit is overloaded by comparing the measured current with the circuit breaker rating. [REF-07 'Evaluating the measurements']"
  - "Current sensors: If the measurements are in range but the drive resets or breakers open, log power quality over a longer period to catch intermittent supply problems. [REF-07 'Evaluating the measurements']"
  - "Current sensors: Calculate voltage unbalance (100 x the largest deviation from the three-phase average / the average). As little as 2 percent at the drive input can cause excessive current in one or more phases and trip the drive's overload protection. [REF-07 'Voltage and Current Unbalance']"
  - "Current sensors: Calculate current unbalance the same way; for three-phase motors it should not exceed 10 percent. If current is unbalanced without voltage unbalance, look for another cause such as faulty insulation or a phase shorted to ground. [REF-07 'Voltage and Current Unbalance']"
  - "All sensor types: Record the instrument, standards used, readings and personnel in the calibration log or project logbook. [REF-02 §7.0, p.15]"
safety_note: >-
  For pressure transmitters: follow all plant safety rules and procedures [REF-01 §6.4.1, p.76]. Do not remove the cover
  in explosive atmospheres when the circuit is live [REF-01 §6.4, p.76]. Explosions could result in death or serious
  injury [REF-01 p.2]. For temperature transmitters: do not remove the connection head cover in explosive atmospheres
  when the circuit is live, use extreme caution when touching leads and terminals because electrical shock could cause
  death or serious injury, and do not remove the thermowell while in operation [REF-06 p.2].
source:
  - "REF-01: Rosemount 3051P In-Line Pressure Transmitter with HART Protocol, Reference Manual 00809-0700-4001 Rev. AD (2024-04), §2.10.2, §5.3.1, §5.4.2, §6.2.1, §6.2.4, §6.2.6, §6.2.7, §6.4, §6.4.1"
  - "REF-02: U.S. EPA Region 1, EQASOP-FieldCalibrat3 Rev. 3 (2017), §5.1, §7.0"
  - "REF-06: Rosemount 3144P Temperature Transmitter, Reference Manual 00809-0100-4021 Rev. JD (2024-02), p.2, §2.2.2, §2.7, §2.8, §3.11.3, §3.22"
  - "REF-07: Fluke, How to troubleshoot motors and drives, starting at the inputs (application note), sections on nominal values, evaluating measurements, and voltage and current unbalance"
""",

    "SOP-SHIFT-01.yaml": """sop_id: SOP-SHIFT-01
title: "Check calibration and wiring after a persistent offset in a signal"
scenario: shift
when_to_use: >-
  Anomaly window (prediction = 1) whose detected_scenario is shift, i.e. the signal moved to a different level and
  stayed there. This is a measurement-chain verification procedure: it helps check whether the offset comes from
  instrument calibration, sensor configuration or wiring, or the operating conditions. It does not identify the root
  cause of the shift. Steps are grouped by sensor type: pressure (REF-01), temperature (REF-06 and REF-02) and motor
  current (REF-07). Only the steps for the type of the culprit sensor apply, plus the steps marked All sensor types. For
  a sensor whose type is unknown (for example Pump sensor_XX) apply nothing until the maintenance owner confirms the
  type. The current steps are measurements on an energized motor circuit; REF-07 states no safety rules, so the site
  electrical safety procedure applies.
steps:
  - "Pressure sensors: Apply a known pressure and compare it with the digital pressure reading. If they do not match, a digital trim is needed. [REF-01 §5.3.1, p.56]"
  - "Pressure sensors: Compare the reported analog output with the live analog output. If they do not match, an analog output trim is needed. [REF-01 §5.3.1, p.56]"
  - "Pressure sensors: If the milliamp reading is low or high: verify the applied pressure, verify the 4 and 20 mA range points, confirm the output is not in alarm, and check wiring polarity. [REF-01 §6.2.3, p.69]"
  - "Pressure sensors: If the digital pressure reading is low or high: check for blockage in the impulse piping or low wet-leg fill, verify calibration and the accuracy of the test equipment, and check the pressure calculations. [REF-01 §6.2.5, p.70]"
  - "Pressure sensors: In field calibration, a sensor zero (lower) trim compensates for mounting-position pressure effects. Do not perform a zero trim on absolute pressure transmitters. [REF-01 §5.2, p.55; §5.4.1, p.58]"
  - "Temperature sensors: Compare the sensor with a NIST-traceable reference thermometer in the same water bath at two temperatures; the sensor must agree within its stated accuracy (for example 0.2 °C), otherwise consult the manufacturer. The source notes this check is not normally done in the field. [REF-02 §5.1, pp.6-7]"
  - "Temperature sensors: Check that the sensor type and number of wires configured in the transmitter match the installed sensor. [REF-06 §3.7.3, p.45]"
  - "Temperature sensors: For a 2-wire RTD, lead wire resistance adds an error and significant errors can occur if the leads are longer than about one foot of 20 AWG wire. Use a 3- or 4-wire connection, or enter the measured lead resistance with the 2-wire offset command. [REF-06 §2.6, p.27; §3.7.7, p.47]"
  - "Temperature sensors: Check that the transmitter housing stays within its -40 to 85 °C ambient limit. Heat from the process is transferred to the housing, so near the limit consider lagging, a longer extension or remote mounting. [REF-06 §2.1.3, p.11]"
  - "Temperature sensors: Remove the terminal compartment cover and inspect the transmitter for moisture and corrosion. [REF-06 §2.3, p.16]"
  - "Current sensors: Compare the measured motor current with the nameplate rating and the nominal supply values; current should never exceed the nameplate rating. [REF-07 'What are the nominal voltage, current, and frequency?']"
  - "Current sensors: If the voltage is consistently too high, consult the electric utility. If it is too low, check whether the local circuit is overloaded. [REF-07 'Evaluating the measurements']"
  - "Current sensors: Calculate current unbalance across the three phases (100 x the largest deviation from the average / the average); for three-phase motors it should not exceed 10 percent. [REF-07 'Voltage and Current Unbalance']"
  - "All sensor types: Check the instrument in measurement mode against a standard and compare the reading with the initial calibration value. [REF-02 §6.0, p.14]"
  - "All sensor types: If the check value is outside the project acceptance criteria, qualify the measurement data and recalibrate. [REF-02 §6.0, p.14; §4.0, p.5]"
  - "All sensor types: Record the instrument, standards used, readings and personnel in the calibration log or project logbook. [REF-02 §7.0, p.15]"
safety_note: >-
  For pressure transmitters: follow all plant safety rules and procedures [REF-01 §6.4.1, p.76]. Do not remove the cover
  in explosive atmospheres when the circuit is live [REF-01 §6.4, p.76]. Explosions could result in death or serious
  injury [REF-01 p.2]. For temperature transmitters: do not remove the connection head cover in explosive atmospheres
  when the circuit is live, use extreme caution when touching leads and terminals because electrical shock could cause
  death or serious injury, and do not remove the thermowell while in operation [REF-06 p.2].
source:
  - "REF-01: Rosemount 3051P In-Line Pressure Transmitter with HART Protocol, Reference Manual 00809-0700-4001 Rev. AD (2024-04), §5.2, §5.3.1, §5.4.1, §6.2.3, §6.2.5, §6.4, §6.4.1"
  - "REF-02: U.S. EPA Region 1, EQASOP-FieldCalibrat3 Rev. 3 (2017), §4.0, §5.1, §6.0, §7.0"
  - "REF-06: Rosemount 3144P Temperature Transmitter, Reference Manual 00809-0100-4021 Rev. JD (2024-02), p.2, §2.1.3, §2.3, §2.6, §3.7.3, §3.7.7"
  - "REF-07: Fluke, How to troubleshoot motors and drives, starting at the inputs (application note), sections on nominal values, evaluating measurements, and voltage and current unbalance"
""",

    "SOP-DRIFT-01.yaml": """sop_id: SOP-DRIFT-01
title: "Inspect the measurement and its system after a slow, continuous change in readings"
scenario: drift
when_to_use: >-
  Anomaly window (prediction = 1) whose detected_scenario is drift, i.e. a slow, continuous directional change in
  readings over time. This is an inspection procedure: it lists what is worth checking when readings drift. It does not
  identify the root cause. An air leak is only one possible cause of a pressure drift, and the procedure does not assume
  it. It does not include a review of historical readings, because no source describes that step. Steps are grouped by
  sensor type. For pressure the steps inspect a compressed-air supply system (REF-05 and REF-04); for temperature they
  check the sensor and transmitter (REF-06 and REF-02); for motor current they check the supply and the motor current
  (REF-07). Only the steps for the type of the culprit sensor apply, plus the steps marked All sensor types. The
  pressure steps apply only after the maintenance owner confirms that the sensor belongs to a compressed-air system. For
  a sensor whose type is unknown (for example Pump sensor_XX) apply nothing until the maintenance owner confirms the
  type. The current steps are measurements on an energized motor circuit; REF-07 states no safety rules, so the site
  electrical safety procedure applies.
steps:
  - "Pressure sensors: Before disassembling anything, consult the OEM service manual and safely de-pressurize the air system. [REF-05 §2, p.1]"
  - "Pressure sensors: Run a functional check of the air compressor, verify the correct cut-in and cut-out pressure settings, and perform a rate (time-of-rise) test to normal operating pressure to verify compressor integrity. [REF-05 §2.5.1, p.3]"
  - "Pressure sensors: Verify the operation of the compressor unloaders and drain valves. [REF-05 §2.5.1, p.3]"
  - "Pressure sensors: Check the air dryer control valves as the OEM specifies, including the switching timing between multiple drying towers. [REF-05 §2.5.1, pp.2-3]"
  - "Pressure sensors: Inspect the compressor pump and fittings, the reservoir fittings, and the hoses, connections and piping for leakage. [REF-05 §2.5.1, p.2; §2.5.2, p.3; §2.5.3, p.3]"
  - "Pressure sensors: Estimate the leakage percentage. For start/stop compressors use the on-load time T and the off-load time t: leakage (%) = T x 100 / (T + t). For other control strategies measure how long the pressure takes to fall from P1 to P2. [REF-04 pp.F7-1 to F7-2]"
  - "Pressure sensors: Compare the result with the guideline that leakage should be less than 10% in a well-maintained system. This is a maintenance guideline, not a fault threshold. [REF-04 p.F7-2]"
  - "Pressure sensors: Locate leaks with an ultrasonic acoustic detector, or by applying soapy water to suspect areas. Pressure regulators are listed as a common leak source. [REF-04 pp.F7-1 to F7-2]"
  - "Pressure sensors: Repair leaks by tightening connections, correcting improperly applied thread sealant, or replacing faulty couplings, fittings, pipe sections, hoses, joints, drains and traps. [REF-04 p.F7-2]"
  - "Pressure sensors: Isolate equipment that is no longer in use with a valve in the distribution system, and re-evaluate the compressor control system after leaks are repaired. [REF-04 p.F7-3]"
  - "Temperature sensors: Compare the sensor with a NIST-traceable reference thermometer in the same water bath at two temperatures; the sensor must agree within its stated accuracy (for example 0.2 °C), otherwise consult the manufacturer. The source notes this check is not normally done in the field. [REF-02 §5.1, pp.6-7]"
  - "Temperature sensors: If two sensors measure the same temperature on one transmitter, use the Sensor Drift Alert. It flags a difference between the sensors above a set limit but does not say which sensor is drifting, so view each sensor's trend on the host to find it. [REF-06 Sensor Drift Alert configuration (inside §3.7), pp.85-86]"
  - "Temperature sensors: Remove the terminal compartment cover and inspect the transmitter for moisture and corrosion. [REF-06 §2.3, p.16]"
  - "Current sensors: Compare the measured motor current with the nameplate rating and the nominal supply values; current should never exceed the nameplate rating. [REF-07 'What are the nominal voltage, current, and frequency?']"
  - "Current sensors: If the voltage is too low, check whether the local circuit is overloaded by comparing the measured current with the circuit breaker rating. [REF-07 'Evaluating the measurements']"
  - "Current sensors: Calculate current unbalance across the three phases; for three-phase motors it should not exceed 10 percent. If current is unbalanced without voltage unbalance, look for another cause such as faulty insulation or a phase shorted to ground. [REF-07 'Voltage and Current Unbalance']"
  - "All sensor types: Check the instrument in measurement mode against a standard and compare the reading with the initial calibration value to measure how far it has drifted. If the check value is outside the project drift criteria, the measurement data must be qualified. [REF-02 §6.0, p.14]"
  - "All sensor types: Record the instrument, standards used, readings and personnel in the calibration log or project logbook. [REF-02 §7.0, p.15]"
safety_note: >-
  For compressed-air systems: wear eye and face protection meeting minimum ANSI standards, and safely de-pressurize the
  air system before disassembly, because releasing pressure can propel debris and whip air lines [REF-05 §2, p.1; §2.3,
  p.2]. For temperature transmitters: do not remove the connection head cover in explosive atmospheres when the circuit
  is live, use extreme caution when touching leads and terminals because electrical shock could cause death or serious
  injury, and do not remove the thermowell while in operation [REF-06 p.2].
source:
  - "REF-02: U.S. EPA Region 1, EQASOP-FieldCalibrat3 Rev. 3 (2017), §5.1, §6.0, §7.0"
  - "REF-04: Compressed Air System Leaks, Compressed Air Systems Fact Sheet #7 (Improving Compressed Air System Performance: A Sourcebook for Industry), May 2026, Rev. 1, pp.F7-1 to F7-3"
  - "REF-05: APTA RT-VIM-S-003-02 Rev 3, Air Supply and Air Storage Systems Periodic Inspection and Maintenance (2017-12-06), §2, §2.3, §2.5.1, §2.5.2, §2.5.3"
  - "REF-06: Rosemount 3144P Temperature Transmitter, Reference Manual 00809-0100-4021 Rev. JD (2024-02), p.2, §2.3, Sensor Drift Alert configuration (pp.85-86)"
  - "REF-07: Fluke, How to troubleshoot motors and drives, starting at the inputs (application note), sections on nominal values, evaluating measurements, and voltage and current unbalance"
""",

}

OUTPUT_DIR = Path(__file__).resolve().parent / "sops"


def build(output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in SOPS_DATA.items():
        (output_dir / filename).write_text(content, encoding="utf-8", newline="\n")
        print(f"{filename} created")


if __name__ == "__main__":
    build()
