"""Synthetic, labelled commissioning notes for training the ML classifier.

Notes are composed from per-category templates and shared vocabulary, with varied phrasing, shorthand,
context clauses and typos. Written without reference to eval/labelled_notes.csv, which stays a held-out test set.
"""

import argparse
import csv
import random
import re
from pathlib import Path

EQUIPMENT = {
    "UPS": ("UPS", ["UPS", "UPS module", "UPS system"]),
    "generator": ("GEN", ["generator", "genset", "diesel generator"]),
    "chiller": ("CHL", ["chiller", "air-cooled chiller", "water-cooled chiller"]),
    "CRAH": ("CRAH", ["CRAH", "CRAH unit", "computer room air handler"]),
    "CRAC": ("CRAC", ["CRAC", "CRAC unit"]),
    "AHU": ("AHU", ["AHU", "air handling unit"]),
    "switchgear": ("SWG", ["switchgear", "LV switchboard", "MV switchgear", "main switchboard"]),
    "PDU": ("PDU", ["PDU", "power distribution unit"]),
    "RPP": ("RPP", ["RPP", "remote power panel"]),
    "transformer": ("TX", ["transformer", "cast resin transformer"]),
    "ATS": ("ATS", ["ATS", "automatic transfer switch"]),
    "STS": ("STS", ["STS", "static transfer switch"]),
    "busway": ("BUS", ["busway", "busduct", "overhead busway"]),
    "pump": ("PMP", ["pump", "chilled water pump", "condenser water pump"]),
    "cooling tower": ("CT", ["cooling tower"]),
    "battery": ("BAT", ["battery string", "battery cabinet", "VRLA string"]),
    "VFD": ("VFD", ["VFD", "variable speed drive"]),
    "fuel system": ("FUEL", ["fuel polishing skid", "day tank", "fuel transfer pump"]),
    "fire": ("FIRE", ["fire suppression panel", "VESDA panel"]),
    "lighting": ("LTG", ["lighting control panel"]),
}
SITES = ["SIN1", "SIN2", "SIN3", "JKT1", "JKT2", "KUL1", "SYD1", "TYO2", "HKG1", "BOM1"]
VENDORS = ["vendor", "OEM", "manufacturer", "supplier", "factory"]
PARTIES = [
    "contractor",
    "electrical contractor",
    "mechanical contractor",
    "installer",
    "subcontractor",
    "M&E contractor",
]
TESTS = [
    "pre-functional test",
    "functional performance test",
    "IST",
    "integrated systems test",
    "load bank test",
    "L3 test",
    "L4 testing",
    "start-up",
    "witness test",
    "black building test",
    "heat load test",
    "site acceptance test",
    "walkdown",
]

SLOTS = {
    # equipment_defect
    "part": [
        "rectifier module",
        "inverter",
        "IGBT",
        "control board",
        "PSU",
        "fan",
        "EC fan",
        "compressor",
        "contactor",
        "relay",
        "breaker",
        "trip unit",
        "capacitor bank",
        "AVR",
        "governor",
        "starter motor",
        "fuel injector",
        "radiator",
        "pump seal",
        "impeller",
        "bearing",
        "display panel",
        "temperature sensor",
        "pressure transducer",
        "flow switch",
        "valve actuator",
        "battery jar",
        "static switch",
        "cooling fan",
        "heat exchanger",
        "expansion valve",
        "condenser coil",
        "motor winding",
        "auxiliary contact",
    ],
    "fault": [
        "failed",
        "failed on arrival",
        "found faulty",
        "dead on arrival",
        "burnt out",
        "cracked",
        "shorted",
        "seized",
        "not powering up",
        "intermittently failing",
        "overheating",
        "tripping on internal fault",
        "showing internal fault code",
        "damaged at the factory",
        "leaking",
        "noisy and vibrating",
        "out of tolerance",
        "corroded internally",
        "broken",
    ],
    "defect_fix": [
        "replaced under warranty",
        "vendor to supply replacement",
        "returned to factory",
        "spare fitted",
        "awaiting replacement part",
        "RMA raised",
        "vendor engineer attending",
        "unit swapped out",
        "warranty claim submitted",
    ],
    # installation_workmanship
    "work_fault": [
        "loose termination",
        "loose lug",
        "under-torqued busbar joint",
        "incorrect phase rotation wiring",
        "crossed CT wiring",
        "missing earth bond",
        "earth strap not connected",
        "cable damaged during pulling",
        "insulation nicked during installation",
        "unsealed cable gland",
        "missing gland plate",
        "pipe insulation incomplete",
        "flange gasket not seated",
        "missing pipe support",
        "condensate drain installed without fall",
        "anti-vibration mounts not installed",
        "shipping brackets not removed",
        "unit not levelled",
        "debris left inside panel",
        "missing blanking plates",
        "cable tray overfilled",
        "bend radius too tight on cable",
        "wrong size lugs used",
        "conduit not fixed",
        "labels missing",
        "mislabelled circuit",
        "mislabelled cables",
        "fire stopping incomplete",
        "ductwork not sealed",
        "valve installed backwards",
        "flow sensor fitted in wrong orientation",
        "wiring does not follow termination schedule",
        "screws missing from panel cover",
        "cables routed across access panel",
        "paint damage from installation",
        "copper pipe brazing poor",
    ],
    "work_fix": [
        "retorque required",
        "contractor to rectify",
        "rework required",
        "installer to correct",
        "re-terminate and retest",
        "contractor to reinstall",
        "rectification by installer",
        "tighten and thermal scan again",
        "redo and re-inspect",
        "make good and close out",
    ],
    "work_find": [
        "found during walkdown",
        "found on inspection",
        "picked up by thermal imaging",
        "noted at L2 inspection",
        "found during IR scan",
        "identified at QA check",
        "spotted during punch walk",
    ],
    # design_issue
    "design_fault": [
        "undersized",
        "oversized",
        "rated below design load",
        "not rated for the fault level",
        "short of N+1 capacity",
        "selected with the wrong voltage",
        "unable to meet design airflow",
        "unable to reach design supply temperature at peak ambient",
        "breaker rating inconsistent with discrimination study",
        "cable size inadequate for volt drop",
        "lacking redundancy required by the basis of design",
    ],
    "design_gap": [
        "insufficient service clearance",
        "no maintenance access",
        "no isolation valve provided in design",
        "no bypass provided for maintenance",
        "pipework layout clashes with cable tray",
        "drawings show no drain point",
        "single point of failure in the power path",
        "no provision for future expansion",
        "conflicting dimensions between architectural and MEP drawings",
        "no space allocated for the second feed",
        "door swing clashes with equipment",
        "heat rejection inadequate at design day",
        "airflow path short-circuits hot aisle",
        "spec mismatch between equipment schedule and single line diagram",
    ],
    "design_fix": [
        "design team to review",
        "RFI raised to designer",
        "engineer of record to advise",
        "design change required",
        "consultant to reissue",
        "redesign under review",
        "awaiting design response",
        "variation likely",
        "query to design consultant",
    ],
    # controls_integration
    "ctrl_fault": [
        "point mapping wrong",
        "points mapped to wrong addresses",
        "alarm not reaching BMS",
        "setpoint not writable from BMS",
        "graphics show incorrect status",
        "trend logging not configured",
        "Modbus comms dropping",
        "BACnet device ID clash",
        "SNMP traps not received",
        "EPMS not reading meter values",
        "scaling wrong on analogue input",
        "PLC logic not following sequence of operation",
        "control loop hunting",
        "PID tuning unstable",
        "staging logic incorrect",
        "lead/lag rotation not working",
        "time sync missing on controller",
        "SCADA screen shows stale values",
        "integration gateway dropping packets",
        "wrong units displayed on graphics",
        "interlock not implemented in software",
        "alarm priorities not configured",
        "failover between controllers not working",
        "setpoint reverts after controller reboot",
        "sensor reading inverted in software",
    ],
    "ctrl_fix": [
        "controls contractor to update program",
        "integrator to remap",
        "BMS vendor to correct",
        "software update required",
        "reprogram and retest",
        "controls team investigating config",
        "update points list and retest",
        "integrator reviewing database",
    ],
    "system": ["BMS", "EPMS", "SCADA", "PLC", "DCIM", "controller", "BMS head end", "control system"],
    # documentation
    "doc": [
        "O&M manual",
        "as-built drawings",
        "test certificate",
        "factory acceptance test report",
        "FAT report",
        "calibration certificate",
        "datasheet",
        "submittal",
        "commissioning script",
        "points list",
        "warranty certificate",
        "torque records",
        "cable test results",
        "insulation resistance test sheets",
        "spare parts list",
        "training records",
        "method statement",
        "redline markups",
        "schematics",
        "pre-functional checklist",
        "IST script",
        "maintenance schedule",
        "panel schedule",
        "type test certificate",
        "material approval",
    ],
    "doc_fault": [
        "not submitted",
        "missing",
        "outstanding",
        "incomplete",
        "not yet received",
        "out of date",
        "does not match installed equipment",
        "unsigned",
        "wrong revision issued",
        "missing serial numbers",
        "rejected at review",
        "still in draft",
        "not uploaded to the CDE",
        "missing pages",
        "references the wrong model number",
    ],
    "doc_fix": [
        "contractor to submit",
        "vendor to provide",
        "chase with supplier",
        "resubmit for review",
        "required before handover",
        "blocking close-out",
        "follow up at next coordination meeting",
        "document controller chasing",
        "needed for practical completion",
    ],
}

TEMPLATES = {
    "equipment_defect": [
        "{part} on {tag} {fault}",
        "{tag} {part} {fault}, {defect_fix}",
        "{part} {fault} on {tag} during {test}",
        "During {test} the {eq} {part} {fault}",
        "{tag}: {part} {fault}. {defect_fix}",
        "{eq} {tag} {part} {fault} after {n} hours run",
        "{vendor} confirmed {part} defect on {tag}, {defect_fix}",
        "Manufacturing defect in {part} of {tag}",
        "{tag} delivered with damaged {part}",
        "{part} {fault} on {tag}, root cause traced to defective component",
        "Internal component failure on {tag} {part}, {defect_fix}",
        "{tag} alarm: {part} {fault}, reset did not clear",
        "{eq} {tag} failed {test} due to {part} fault",
        "Replacement {part} for {tag} also {fault}",
        "{part} leak on {tag}, seal defective from factory",
        "{tag} will not start, {part} {fault}",
        "Batch of {part}s from {vendor} {fault}, {tag} affected",
        "{tag} {part} running hot, {vendor} suspects bad component",
        "Excessive vibration on {tag}, {part} bearing defective",
        "{tag} lost output when {part} {fault}",
    ],
    "installation_workmanship": [
        "{work_fault} on {tag}, {work_fix}",
        "{tag}: {work_fault}",
        "{work_fault} at {tag} {work_find}",
        "{work_find}: {work_fault} on {eq} {tag}",
        "{party} left {work_fault} on {tag}",
        "{tag} {work_fault}, {party} to rectify",
        "Poor workmanship on {tag}, {work_fault}",
        "{work_fault} on {tag} incomer, {work_fix}",
        "Hot spot on {tag} {work_find}, caused by {work_fault}",
        "{eq} {tag} installed incorrectly: {work_fault}",
        "{tag} failed {test} because of {work_fault}",
        "{work_fault} and {work_fault2} on {tag}",
        "Installation defect at {tag}: {work_fault}. {work_fix}",
        "{party} workmanship issue on {tag}, {work_fault}",
        "{tag} not installed per drawings, {work_fault}",
        "Leak at {tag} caused by {work_fault}, {work_fix}",
        "{tag} tripped during {test}, traced to {work_fault}",
        "Site installation not to standard on {tag}, {work_fault}",
    ],
    "design_issue": [
        "{tag} {design_fault}, {design_fix}",
        "{eq} {tag} {design_fault} for the data hall load",
        "{design_gap} at {tag}, {design_fix}",
        "{tag}: {design_gap}",
        "Design issue on {tag}: {design_gap}",
        "{design_gap} for {eq} {tag}. {design_fix}",
        "{tag} {design_fault} per load calculation, {design_fix}",
        "During {test} {tag} could not hold load: {design_fault} as designed",
        "{eq} as specified is {design_fault}, {design_fix}",
        "Basis of design does not cover {tag} failure scenario, {design_fix}",
        "{tag} {design_fault}; installed per drawings, so design to resolve",
        "Drawings for {tag} show {design_gap}, {design_fix}",
        "Specification for {tag} {design_fault}",
        "{design_gap} identified near {tag} at {test}, {design_fix}",
        "{tag} built per design but {design_fault}",
        "Capacity shortfall on {tag}: {design_fault}",
    ],
    "controls_integration": [
        "{system} {ctrl_fault} for {tag}",
        "{tag}: {ctrl_fault}, {ctrl_fix}",
        "{ctrl_fault} between {tag} and {system}",
        "{system} integration issue on {tag}, {ctrl_fault}",
        "During {test} {system} {ctrl_fault} for {tag}",
        "{tag} {ctrl_fault}. {ctrl_fix}",
        "{tag} values on {system} differ from local display, {ctrl_fault}",
        "{system} not showing {tag} alarms, {ctrl_fault}",
        "{tag} sequence failed at {test}: {ctrl_fault}",
        "{ctrl_fault} on {tag}, {ctrl_fix}",
        "{tag} did not stage correctly, {system} {ctrl_fault}",
        "Comms loss between {tag} and {system}, {ctrl_fix}",
        "{system} reports {tag} offline although unit running, {ctrl_fault}",
        "Software issue on {tag} controller: {ctrl_fault}",
        "{tag} setpoint drifts during {test}, {ctrl_fault}",
        "Network config on {tag} gateway wrong, {system} {ctrl_fault}",
    ],
    "documentation": [
        "{doc} for {tag} {doc_fault}",
        "{tag} {doc} {doc_fault}, {doc_fix}",
        "{doc} {doc_fault} for {eq} {tag}",
        "{tag}: {doc} {doc_fault}",
        "{doc_fix}: {doc} for {tag} {doc_fault}",
        "Cannot close {tag} until {doc} provided, currently {doc_fault}",
        "{doc} and {doc2} for {tag} {doc_fault}",
        "{vendor} has not supplied {doc} for {tag}",
        "{tag} {test} paperwork {doc_fault}, {doc_fix}",
        "Handover pack for {tag} {doc_fault}: {doc}",
        "{doc} for {tag} {doc_fault}; {doc_fix}",
        "Records for {tag} {test} {doc_fault}",
        "{doc} received for {tag} but {doc_fault}",
        "{tag} closed out on site, {doc} still {doc_fault}",
    ],
}
PREFIXES = ["", "", "", "", "Observed: ", "Cx note: ", "Punch item: ", "Issue: ", "Update: ", "Snag: "]
SUFFIXES = [
    "",
    "",
    "",
    "",
    "",
    "",
    ". Raised at site meeting",
    ". Retest booked",
    ", impacts IST schedule",
    ". Severity high",
    ", photos attached",
    ". Level 3 hold point",
    ". Awaiting response",
    ", cc PM",
    ". Logged by Cx agent",
]
ABBREV = {
    "replacement": "repl",
    "required": "reqd",
    "contractor": "contr",
    "temperature": "temp",
    "during": "dur.",
    "drawings": "dwgs",
    "with": "w/",
    "submitted": "subm",
    "information": "info",
}


def _fill(template: str, rng: random.Random, tag: str, eq: str) -> str:
    def pick(name: str) -> str:
        base = re.sub(r"\d$", "", name)
        match base:
            case "tag":
                return tag
            case "eq":
                return eq
            case "test":
                return rng.choice(TESTS)
            case "vendor":
                return rng.choice(VENDORS)
            case "party":
                return rng.choice(PARTIES)
            case "n":
                return str(rng.choice([2, 4, 8, 12, 24, 48]))
        return rng.choice(SLOTS[base])

    text = re.sub(r"\{(\w+)\}", lambda m: pick(m.group(1)), template)
    return text[0].upper() + text[1:]


def _noise(text: str, rng: random.Random) -> str:
    if rng.random() < 0.15:
        text = " ".join(ABBREV.get(w, w) for w in text.split())
    if rng.random() < 0.1:
        text = text.lower()
    if rng.random() < 0.08 and len(text) > 20:
        i = rng.randrange(1, len(text) - 1)
        text = text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    return text


def make_note(category: str, rng: random.Random) -> str:
    prefix, eqs = EQUIPMENT[rng.choice(list(EQUIPMENT))]
    tag = f"{prefix}-{rng.choice(SITES)}-{rng.choice('ABCD')}-{rng.randint(1, 24):02d}"
    if rng.random() < 0.1:
        tag = tag.replace("-", "", 1)
    body = _fill(rng.choice(TEMPLATES[category]), rng, tag, rng.choice(eqs))
    return _noise(rng.choice(PREFIXES) + body + rng.choice(SUFFIXES), rng)


def build(per_category: int = 800, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    seen, rows = set(), []
    for category in TEMPLATES:
        attempts = 0
        while sum(r["category"] == category for r in rows) < per_category and attempts < per_category * 20:
            attempts += 1
            note = make_note(category, rng)
            if note.lower() not in seen:
                seen.add(note.lower())
                rows.append({"notes": note, "category": category})
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a synthetic labelled training set for the ML classifier")
    parser.add_argument("--per-category", type=int, default=800)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("data/train.csv"))
    args = parser.parse_args()

    rows = build(args.per_category, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["notes", "category"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
