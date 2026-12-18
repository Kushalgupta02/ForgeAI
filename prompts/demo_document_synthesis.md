# Demo Document Synthesis Prompts & Specifications

This file preserves the exact synthesis prompts/specifications used to generate the synthetic corpora for **Demo A (HR Policy)** and **Demo B (Marine Ship-Spare Procurement)** via `scripts/generate_demo_docs.py`.

## Demo A — HR / Employee Policy Corpus Synthesis Prompt
> Create three realistic multi-section corporate HR policy PDFs for shore-based maritime logistics staff ("OceanLine Shore Operations"):
> 1. `01_Shore_Leave_and_Attendance_Policy.pdf`: Standard working hours (09:00–17:30 Mon–Fri, core hours 10:00–16:00), annual paid leave (24 days, 5-day carryover cap, 14-day advance notice for >3 consecutive days), sick leave (10 days paid, doctor's note required beyond 2 consecutive days), parental leave (16 weeks primary, 4 weeks secondary after 12 months tenure), bereavement leave (5 days immediate family, 2 days extended), and unexcused absence escalation.
> 2. `02_Remote_Work_and_Travel_Reimbursement.pdf`: Hybrid work policy (up to 2 remote days/week after 90-day probation with manager approval, banned on client audit days), workspace setup stipend ($400 one-time + $50/month internet reimbursement), domestic meal per diem ($65/day), international meal per diem ($95/day), flight classes (economy under 6h, business >8h with VP approval), hotel limits ($180/night domestic, $260/night international), and 14-day expense submission deadline.
> 3. `03_Benefits_and_Code_of_Conduct.pdf`: Day-1 Group Health & Dental coverage (80% employer / 20% employee premium split), $1,500 annual L&D reimbursement with manager pre-approval and passing grade >= 75%, code of conduct (gift acceptance cap $75, mandatory conflict-of-interest disclosure for outside consulting, strict data security / zero-harassment reporting via confidential ethics hotline).
>
> Intentionally OMIT executive equity vesting schedules and 2027 relocation bonus formulas so Demo A naturally validates ForgeAI's Groundability Guard.

## Demo B — Marine / Ship-Spare Procurement Corpus Synthesis Prompt
> Create a multi-format procurement corpus combining a structured CSV catalogue and two operational PDFs:
> 1. `marine_spares_catalogue.csv`: 18 marine vessel spare parts across propulsion, fuel injection, cooling pumps, valves, bearings, and filtration with exact SKUs (`IMP-402-SS`, `GSK-109-NI`, `INJ-884-BO`, etc.), manufacturer, `unit_price_usd`, `stock_qty`, `min_order_qty`, `lead_time_days`, `port_hub`, `weight_kg`, and `criticality`.
> 2. `01_Approved_Supplier_Directory.pdf`: Approved suppliers (`Nordic Marine Propulsion`, `Fuji Heavy Spares`, `Rhine Hydraulics GmbH`, `SeaSeal Singapore`), payment terms (Net-30 / Net-45), volume discount (5% off single-supplier orders >= $5,000), warranty terms (12 months or 2,000 running hours), and mandatory ISO-9001 + Class Type Approval certificates.
> 3. `02_Procurement_and_Freight_Policy.pdf`: Approval tiers (<= $2,500 Port Buyer / Chief Engineer; $2,501–$15,000 Fleet Procurement Manager; > $15,000 Technical Director + 3 quotes), standard shipping fee ($180 flat under $2,000, waived >= $2,000), express air freight surcharge (15% of part subtotal or $250 minimum, whichever is greater, reducing lead time by 50% rounded up, prohibited for hazardous/lithium parts), and +3 business day customs buffer outside home hub.
>
> Intentionally OMIT live AIS vessel GPS feeds so Demo B validates both dynamic tool selection (`csv_lookup` + `calculator`, rejecting `weather_api`) and Groundability Guard gap flagging.
