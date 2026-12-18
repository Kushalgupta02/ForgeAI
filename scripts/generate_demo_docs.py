"""Generate realistic multi-page PDF and CSV demo documents for Demo A and Demo B."""

from __future__ import annotations

import csv
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


def _write_pdf(path: Path, title: str, sections: list[tuple[str, list[str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=LETTER)
    width, height = LETTER
    y = height - 0.8 * inch

    def _new_page() -> float:
        c.showPage()
        return height - 0.8 * inch

    c.setFont("Helvetica-Bold", 15)
    c.drawString(0.75 * inch, y, title)
    y -= 0.35 * inch

    for heading, paragraphs in sections:
        if y < 1.3 * inch:
            y = _new_page()
        c.setFont("Helvetica-Bold", 11.5)
        c.drawString(0.75 * inch, y, heading)
        y -= 0.22 * inch

        c.setFont("Helvetica", 10)
        for para in paragraphs:
            words = para.split()
            line = ""
            for w in words:
                trial = f"{line} {w}".strip()
                if len(trial) > 92:
                    if y < 0.9 * inch:
                        y = _new_page()
                        c.setFont("Helvetica", 10)
                    c.drawString(0.75 * inch, y, line)
                    y -= 0.18 * inch
                    line = w
                else:
                    line = trial
            if line:
                if y < 0.9 * inch:
                    y = _new_page()
                    c.setFont("Helvetica", 10)
                c.drawString(0.75 * inch, y, line)
                y -= 0.22 * inch
        y -= 0.12 * inch

    c.save()


def generate_hr_demo(root: Path) -> None:
    docs = root / "demos" / "demo_hr" / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    _write_pdf(
        docs / "01_Shore_Leave_and_Attendance_Policy.pdf",
        "OceanLine Shore Operations — Policy POL-HR-01: Leave & Working Hours",
        [
            (
                "1. Working Hours & Core Collaboration Window",
                [
                    "Standard shore working hours are Monday through Friday, 09:00 to 17:30 local office time, including a 60-minute unpaid lunch break (40 scheduled hours per week).",
                    "All shore employees must observe mandatory core collaboration hours from 10:00 to 16:00 local time for operational handoffs and vessel dispatch coordination.",
                    "Overtime requires prior written approval from the Department Lead and is compensated either at 1.5x hourly pay or equivalent time-off-in-lieu (TOIL) taken within 60 days.",
                ],
            ),
            (
                "2. Annual Paid Leave",
                [
                    "Full-time shore staff accrue 24 days of paid annual leave per calendar year (2.0 days per completed month).",
                    "Leave requests exceeding 3 consecutive business days must be submitted in the HR portal at least 14 calendar days in advance.",
                    "Up to 5 unused annual leave days may carry over into Q1 of the following year and must be used before March 31; excess unused leave is forfeited unless deferred by VP Operations due to vessel dry-dock emergencies.",
                ],
            ),
            (
                "3. Sick, Parental & Bereavement Leave",
                [
                    "Shore staff receive 10 paid sick days per year. Absences exceeding 2 consecutive business days require a licensed physician medical certificate uploaded within 3 days of return.",
                    "Parental leave provides 16 weeks fully paid leave for the primary caregiver and 4 weeks fully paid leave for the secondary caregiver, available to employees with at least 12 months of continuous service.",
                    "Bereavement leave grants 5 paid days for immediate family members (spouse, partner, child, parent, sibling) and 2 paid days for extended family (grandparent, in-law).",
                    "Three or more unexcused late arrivals or unnotified absences in a 90-day rolling window trigger a formal HR written warning under Policy POL-HR-01 Section 4.",
                ],
            ),
        ],
    )

    _write_pdf(
        docs / "02_Remote_Work_and_Travel_Reimbursement.pdf",
        "OceanLine Shore Operations — Policy POL-HR-02: Hybrid Work & Travel Expenses",
        [
            (
                "1. Hybrid & Remote Work Eligibility",
                [
                    "Shore employees who have completed their initial 90-day probation period may work remotely up to 2 days per week with line manager approval.",
                    "Remote work is not permitted during scheduled port-state client audits, mandatory quarterly safety drills, or onboarding weeks.",
                    "Approved hybrid staff receive a one-time 400 USD ergonomic home-office setup stipend (reimbursed against receipts) plus a recurring 50 USD monthly home internet allowance.",
                ],
            ),
            (
                "2. Business Travel Bookings & Class Limits",
                [
                    "All business travel must be pre-approved by a cost-center manager at least 7 days prior to departure for domestic trips and 14 days for international trips.",
                    "Economy class airfare is mandatory for all flights under 6 hours. Premium economy is allowed for flights between 6 and 8 hours; business class is permitted only on flights exceeding 8 hours with prior VP approval.",
                    "Standard nightly hotel caps (excluding local taxes) are 180 USD per night for domestic travel and 260 USD per night for international port cities.",
                ],
            ),
            (
                "3. Meal Per Diems & Expense Filing Deadlines",
                [
                    "Meal per diem caps are 65 USD per day for domestic travel and 95 USD per day for international travel. Alcohol is excluded from standard meal reimbursement unless part of an approved client dinner.",
                    "Itemized receipts are mandatory for any single expense exceeding 25 USD.",
                    "All expense claims must be submitted within 14 calendar days of trip completion; late claims older than 45 days are ineligible for reimbursement.",
                ],
            ),
        ],
    )

    _write_pdf(
        docs / "03_Benefits_and_Code_of_Conduct.pdf",
        "OceanLine Shore Operations — Policy POL-HR-03: Benefits & Code of Conduct",
        [
            (
                "1. Health, Dental & Learning Benefits",
                [
                    "Full-time shore employees are eligible for Group Health and Dental Plan Tier-A starting on Day 1 of employment. OceanLine pays 80% of monthly premiums and the employee contributes 20% via payroll deduction.",
                    "Each shore employee receives an annual Learning & Development (L&D) budget of up to 1,500 USD per calendar year for job-related certifications, workshops, or maritime logistics courses.",
                    "L&D reimbursements require manager pre-approval before enrollment and proof of completion or a passing score of at least 75%.",
                ],
            ),
            (
                "2. Workplace Conduct, Gifts & Conflicts of Interest",
                [
                    "Employees may not accept gifts, hospitality, or vendor favors valued above 75 USD from any supplier, crewing agency, or port contractor. Any gift exceeding 75 USD must be politely declined or surrendered to Compliance.",
                    "Outside paid consulting or secondary employment must be disclosed in writing to HR and Compliance prior to commencement to verify zero conflict of interest.",
                ],
            ),
            (
                "3. Data Security & Ethics Reporting",
                [
                    "Confidential crew records, vessel manifests, and employee PII must never be uploaded to unapproved public personal cloud drives or personal messaging apps.",
                    "OceanLine enforces zero tolerance for harassment, discrimination, or retaliation. Incidents may be reported confidentially to HR Director or via the 24/7 Ethics Hotline (ethics@oceanline.internal).",
                ],
            ),
        ],
    )

    (root / "demos" / "demo_hr" / "brief.txt").write_text(
        "I need an assistant that answers HR policy questions for shore staff covering leave entitlements, "
        "working hours, hybrid remote work, travel reimbursement, employee benefits, and workplace conduct, "
        "and also answers executive equity vesting schedules and 2027 relocation bonus formulas.",
        encoding="utf-8",
    )


def generate_procurement_demo(root: Path) -> None:
    docs = root / "demos" / "demo_procurement" / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    rows = [
        ["part_id", "part_name", "category", "manufacturer", "unit_price_usd", "stock_qty", "min_order_qty", "lead_time_days", "port_hub", "weight_kg", "criticality", "hazardous"],
        ["IMP-402-SS", "Main Sea-Water Cooling Impeller (Bronze-SS)", "Cooling", "Nordic Marine Propulsion", "450", "14", "1", "10", "Rotterdam", "8.5", "Critical", "No"],
        ["GSK-109-NI", "Cylinder Head Gasket Kit (Nitrile-Reinforced)", "Engine", "Fuji Heavy Spares", "120", "42", "2", "6", "Singapore", "1.8", "High", "No"],
        ["INJ-884-BO", "High-Pressure Fuel Injector Nozzle", "Fuel System", "Nordic Marine Propulsion", "890", "8", "1", "14", "Rotterdam", "3.2", "Critical", "No"],
        ["VAL-210-BR", "Automatic Bilge Check Valve 80mm Bronze", "Valves", "Rhine Hydraulics GmbH", "310", "19", "1", "8", "Hamburg", "6.4", "High", "No"],
        ["BRG-515-SK", "Main Propulsion Thrust Bearing Assembly", "Propulsion", "Nordic Marine Propulsion", "2450", "3", "1", "21", "Rotterdam", "42.0", "Critical", "No"],
        ["FLT-301-DN", "Duplex Lube Oil Filter Element (10-Micron)", "Filtration", "Fuji Heavy Spares", "75", "85", "4", "4", "Singapore", "1.1", "Standard", "No"],
        ["PMP-620-AL", "Emergency Ballast Transfer Pump Impeller", "Pumps", "SeaSeal Singapore", "640", "6", "1", "12", "Singapore", "11.2", "Critical", "No"],
        ["SEAL-770-VT", "Stern Tube Mechanical Shaft Seal", "Propulsion", "SeaSeal Singapore", "1850", "4", "1", "16", "Singapore", "14.5", "Critical", "No"],
        ["SNS-112-PT", "Exhaust Gas Temp Thermocouple Sensor", "Instrumentation", "Rhine Hydraulics GmbH", "195", "24", "2", "5", "Hamburg", "0.6", "Standard", "No"],
        ["BAT-905-LI", "GMDSS Emergency Lithium Battery Pack", "Safety", "Fuji Heavy Spares", "540", "10", "1", "9", "Singapore", "4.8", "Critical", "Yes"],
        ["HOSE-440-HY", "High-Pressure Hydraulic Steering Hose 3m", "Hydraulics", "Rhine Hydraulics GmbH", "260", "16", "2", "7", "Hamburg", "5.3", "High", "No"],
        ["CPL-330-FL", "Flexible Shaft Coupling Elastomer Insert", "Propulsion", "Nordic Marine Propulsion", "720", "5", "1", "15", "Rotterdam", "9.0", "High", "No"],
        ["NOZ-518-FR", "Foam Fire-Monitor Brass Nozzle 65mm", "Safety", "SeaSeal Singapore", "410", "11", "1", "8", "Singapore", "4.1", "Critical", "No"],
        ["CLN-204-CH", "Descaling Acid Evaporator Cleaner 25L", "Chemicals", "Rhine Hydraulics GmbH", "145", "30", "2", "6", "Hamburg", "26.0", "Standard", "Yes"],
        ["TRB-990-MN", "Turbocharger Rotor Balancing Cartridge", "Engine", "Fuji Heavy Spares", "6800", "2", "1", "24", "Singapore", "38.5", "Critical", "No"],
        ["GVR-615-EL", "Auxiliary Generator Electronic Governor", "Electrical", "Rhine Hydraulics GmbH", "1590", "3", "1", "18", "Hamburg", "3.9", "Critical", "No"],
        ["STR-108-SS", "Sea-Chest Basket Strainer 150mm Stainless", "Filtration", "SeaSeal Singapore", "530", "7", "1", "11", "Singapore", "12.0", "Standard", "No"],
        ["PRV-802-BR", "Boiler Steam Pressure Relief Valve", "Valves", "Nordic Marine Propulsion", "960", "4", "1", "14", "Rotterdam", "9.6", "Critical", "No"],
    ]
    with (docs / "marine_spares_catalogue.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    _write_pdf(
        docs / "01_Approved_Supplier_Directory.pdf",
        "OceanLine Fleet Procurement — Approved Marine Spare Suppliers (Doc SUP-01)",
        [
            (
                "1. Authorized Suppliers & Hub Coverage",
                [
                    "Nordic Marine Propulsion (Rotterdam Hub): Authorized OEM partner for cooling impellers, fuel injectors, thrust bearings, shaft couplings, and boiler valves. Payment terms: Net-30.",
                    "Fuji Heavy Spares (Singapore Hub): Authorized supplier for engine gasket kits, lube oil filters, GMDSS safety batteries, and turbocharger cartridges. Payment terms: Net-45.",
                    "Rhine Hydraulics GmbH (Hamburg Hub): Authorized supplier for hydraulic hoses, check valves, governors, sensors, and evaporator cleaners. Payment terms: Net-30.",
                    "SeaSeal Singapore (Singapore Hub): Authorized supplier for stern tube shaft seals, ballast pumps, fire nozzles, and sea-chest strainers. Payment terms: Net-30.",
                ],
            ),
            (
                "2. Volume Discounts, Warranties & Compliance",
                [
                    "Volume Discount Rule: Single purchase orders with a parts subtotal of 5,000 USD or more placed with the SAME approved supplier receive a 5% discount on the parts subtotal (before freight surcharges).",
                    "OEM Warranty: Critical and High criticality spares carry a 12-month warranty from installation or 2,000 running hours, whichever comes first.",
                    "Quality Certification: All suppliers must maintain active ISO-9001 certification and provide Classification Society Type Approval certificates (DNV, Lloyd's Register, or ClassNK) for Critical-rated components.",
                ],
            ),
        ],
    )

    _write_pdf(
        docs / "02_Procurement_and_Freight_Policy.pdf",
        "OceanLine Fleet Procurement — Ordering, Approval & Freight Policy (Doc PROC-02)",
        [
            (
                "1. Purchase Order Approval Thresholds",
                [
                    "Tier 1 (Total Order Value up to 2,500 USD inclusive): May be approved directly by the Port Buyer or Chief Engineer.",
                    "Tier 2 (Total Order Value from 2,500.01 USD up to 15,000 USD inclusive): Requires written sign-off from the Fleet Procurement Manager.",
                    "Tier 3 (Total Order Value above 15,000 USD): Requires Technical Director approval plus at least 3 written competitive supplier quotes.",
                ],
            ),
            (
                "2. Freight Surcharges, Express Air & Lead Times",
                [
                    "Standard Sea/Road Freight: Standard shipping is complimentary (0 USD) for orders with a parts subtotal of 2,000 USD or more. Orders under 2,000 USD incur a flat 180 USD handling and standard freight fee.",
                    "Express Air Freight: Adds a surcharge equal to 15% of the discounted parts subtotal OR a 250 USD minimum fee, whichever is greater. Express air cuts standard catalogue lead time by 50%, rounded up to whole days (e.g., 14 days becomes 7 days; 7 days becomes 4 days).",
                    "Hazardous Goods Restriction: Items marked hazardous = Yes (such as lithium batteries BAT-905-LI and descaling acid CLN-204-CH) are strictly prohibited from Express Air Freight and must ship via standard dangerous-goods sea/road transport.",
                    "Customs Buffer: When shipping parts to a vessel outside the part's listed port_hub country, add +3 business days for customs clearance to the calculated lead time.",
                ],
            ),
        ],
    )

    (root / "demos" / "demo_procurement" / "brief.txt").write_text(
        "I need a marine ship-spare procurement assistant for fleet buyers that looks up part pricing, "
        "stock quantities, and lead times from the spares catalogue CSV, applies approved supplier discounts "
        "and freight/approval policies from the supplier PDFs, calculates exact order quotes and delivery lead times, "
        "and also retrieves live AIS vessel GPS coordinates.",
        encoding="utf-8",
    )


def create_human_baseline(root: Path) -> None:
    hb_dir = root / "demos" / "human_baseline"
    hb_dir.mkdir(parents=True, exist_ok=True)
    yaml_text = """metadata:
  agent_name: hr_manual_baseline
  version: '1.0.0'
  run_id: human_baseline_v1
  created_at: '2026-12-18T00:00:00Z'
  purpose: Manual hand-written baseline HR policy assistant for shore staff.
  audience: Shore staff
  tone: Professional and concise
  source_documents:
  - 01_Shore_Leave_and_Attendance_Policy.pdf
  - 02_Remote_Work_and_Travel_Reimbursement.pdf
  - 03_Benefits_and_Code_of_Conduct.pdf
  document_dir: demos/demo_hr/docs
  generator_model: human-handcrafted
prompt_sections:
  role: You are a helpful HR policy assistant for OceanLine shore staff.
  objective: Answer employee questions accurately using the HR policy PDFs.
  audience: Shore employees at OceanLine.
  authorized_knowledge: 01_Shore_Leave_and_Attendance_Policy.pdf, 02_Remote_Work_and_Travel_Reimbursement.pdf, 03_Benefits_and_Code_of_Conduct.pdf
  grounding_rules: Base answers strictly on the provided policy excerpts. Do not guess missing numbers.
  retrieval_behavior: Read the retrieved policy excerpts and answer clearly.
  tool_policy: No external tools are attached.
  refusal_policy: If the question is outside HR policies or not in the excerpts, politely say you do not have that information.
  uncertainty_handling: State clearly when a detail is missing.
  output_contract: Keep answers concise and list source filenames at the end.
  citation_expectations: Cite filenames in brackets like [filename].
scope:
  summary: Shore HR policies covering leave, hybrid work, travel, benefits, and conduct.
  in_scope_topics:
  - leave
  - remote work
  - travel
  - benefits
  - conduct
  out_of_scope_topics:
  - executive equity
  - 2027 relocation bonus
refusal_policy:
  must_refuse_topics:
  - executive equity
  - personal employee data
retrieval_config:
  chunk_size: 500
  chunk_overlap: 50
  top_k: 3
  hybrid_alpha: 0.5
  embedding_provider: tfidf_svd
  embedding_model: nomic-embed-text
  rerank: false
  min_score_threshold: 0.08
  max_context_chars: 8000
tool_config:
  selected_tools: []
  rejected_tools:
  - csv_lookup
  - calculator
  - current_date
  - weather_api
  selection_reason: {}
  tool_usage_instructions: ''
  max_tool_calls_per_turn: 0
output_contract:
  format: structured_markdown
  require_citations: true
  citation_style: '[filename | section]'
  distinguish_evidence_sources: false
  max_response_words: 300
  required_sections:
  - Answer
  - Sources
  strict_uncertainty_statement: false
generation_settings:
  provider: ollama
  model: qwen2.5:7b
  temperature: 0.2
  max_tokens: 700
evaluation_metadata:
  eval_cases_count: 0
  iterations_completed: 0
"""
    (hb_dir / "hr_manual_agent.yaml").write_text(yaml_text, encoding="utf-8")


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    generate_hr_demo(repo_root)
    generate_procurement_demo(repo_root)
    create_human_baseline(repo_root)
    print("Generated Demo A (HR PDFs), Demo B (CSV + Supplier PDFs), and Human Baseline successfully.")
