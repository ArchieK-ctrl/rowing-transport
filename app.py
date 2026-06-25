import math
import io
import pandas as pd
import streamlit as st
from pulp import *
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

# ── Constants ────────────────────────────────────────────────────────────────

standard_leg_costs = {
    ('Leamington Spa', 'Campus'): 1.75,
    ('Campus', 'Leamington Spa'): 1.75,
    ('Campus', 'Boathouse'): 2.75,
    ('Boathouse', 'Campus'): 2.75,
    ('Leamington Spa', 'Boathouse'): 1.50,
    ('Boathouse', 'Leamington Spa'): 1.50
}

LEAM_COLOUR   = "DE9D9B"
CAMPUS_COLOUR = "AAC0F0"

# ── Core functions ────────────────────────────────────────────────────────────

def load_and_validate(data_csv):
    """Load CSV and validate columns only."""
    df = pd.read_csv(data_csv)
    df = df.dropna(subset=['Name'])
    df['Capacity'] = df['Capacity'].astype(int)
    df['Name'] = df['Name'].astype(str)

    required = {'Name', 'Pickup location', 'Dropoff location', 'Capacity'}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing columns: {required - set(df.columns)}")

    # Add a Type column to differentiate regular rowers from volunteers
    df['Type'] = 'Regular'
    return df

def inject_volunteers(df):
    """Add separate Outbound and Inbound volunteer drivers if capacity is short."""
    total_people = len(df)
    total_capacity = df['Capacity'].sum()

    num_volunteers = 0
    if total_capacity < total_people:
        shortfall = total_people - total_capacity
        num_volunteers = math.ceil(shortfall / 4.0)

        vol_rows = []
        for k in range(num_volunteers):
            # Outbound only volunteers (they don't need a ride back)
            vol_rows.append({
                'Name': f'Volunteer Out {k+1}',
                'Pickup location': 'Leamington Spa',
                'Dropoff location': 'Leamington Spa', # Unused inbound
                'Capacity': 5,
                'Type': 'VolOut'
            })
            # Inbound only volunteers (they don't need a ride there)
            vol_rows.append({
                'Name': f'Volunteer In {k+1}',
                'Pickup location': 'Leamington Spa', # Unused outbound
                'Dropoff location': 'Leamington Spa',
                'Capacity': 5,
                'Type': 'VolIn'
            })

        df = pd.concat([df, pd.DataFrame(vol_rows)], ignore_index=True)

    return df, num_volunteers

def actual_location(preferred_location, detour):
    """The location a driver actually interacts with first/last, accounting for detours."""
    if detour:
        return 'Campus' if preferred_location == 'Leamington Spa' else 'Leamington Spa'
    return preferred_location

def solve_transport_model(df, leg_costs=standard_leg_costs):
    # Segregate people and drivers based on directionality
    reg_people = df[df['Type'] == 'Regular'].index.tolist()
    reg_drivers = df[(df['Capacity'] > 0) & (df['Type'] == 'Regular')].index.tolist()

    people_out = df[df['Type'].isin(['Regular', 'VolOut'])].index.tolist()
    drivers_out = df[(df['Capacity'] > 0) & df['Type'].isin(['Regular', 'VolOut'])].index.tolist()

    people_in = df[df['Type'].isin(['Regular', 'VolIn'])].index.tolist()
    drivers_in = df[(df['Capacity'] > 0) & df['Type'].isin(['Regular', 'VolIn'])].index.tolist()

    def get_other_loc(loc):
        return 'Campus' if loc == 'Leamington Spa' else 'Leamington Spa'

    # Joint model handles both legs at once
    model = LpProblem("RowingTransport_InOut", LpMinimize)

    # Variables for assignments
    x_out = LpVariable.dicts("out", ((i, j) for i in people_out for j in drivers_out), cat='Binary')
    x_in = LpVariable.dicts("in", ((i, j) for i in people_in for j in drivers_in), cat='Binary')

    # Detour variables
    detour_out = LpVariable.dicts("detour_out", drivers_out, cat='Binary')
    detour_in = LpVariable.dicts("detour_in", drivers_in, cat='Binary')

    # Reward variable to encourage keeping rowers in the same car both ways
    same_car = LpVariable.dicts("same_car", ((i, j) for i in reg_people for j in reg_drivers), cat='Binary')

    # 1. Objective function: Minimize total cost minus a tiny bonus for keeping same passengers
    total_cost_out = 0
    for j in drivers_out:
        pref_pick = df.loc[j, 'Pickup location']
        other_pick = get_other_loc(pref_pick)
        base_cost = leg_costs[(pref_pick, 'Boathouse')]
        det_cost = leg_costs[(pref_pick, other_pick)] + leg_costs[(other_pick, 'Boathouse')] - base_cost
        total_cost_out += base_cost * x_out[j, j] + det_cost * detour_out[j]

    total_cost_in = 0
    for j in drivers_in:
        pref_drop = df.loc[j, 'Dropoff location']
        other_drop = get_other_loc(pref_drop)
        base_cost = leg_costs[('Boathouse', pref_drop)]
        det_cost = leg_costs[('Boathouse', other_drop)] + leg_costs[(other_drop, pref_drop)] - base_cost
        total_cost_in += base_cost * x_in[j, j] + det_cost * detour_in[j]

    # The bonus (£0.01) is small enough not to cause unnecessary detours, 
    # but large enough to break assignment ties by keeping people together.
    same_car_bonus = 0.01 * lpSum(same_car[i, j] for i in reg_people for j in reg_drivers)

    model += (total_cost_out + total_cost_in - same_car_bonus)

    # 2. Constraints: Everyone must have exactly one assignment per direction
    for i in people_out: model += lpSum([x_out[i, j] for j in drivers_out]) == 1
    for i in people_in: model += lpSum([x_in[i, j] for j in drivers_in]) == 1

    # 3. Cars cannot be abandoned: If a regular driver drives outbound, they must drive inbound
    for j in reg_drivers:
        model += x_out[j, j] == x_in[j, j]

    # 4. Outbound Capacity & Detours
    for j in drivers_out:
        model += lpSum([x_out[i, j] for i in people_out]) <= int(df.loc[j, 'Capacity']) * x_out[j, j]
        model += detour_out[j] <= x_out[j, j]
        if df.loc[j, 'Type'] == 'VolOut': model += x_out[j, j] == 1  # VolOut MUST drive

        for i in people_out:
            if df.loc[i, 'Pickup location'] != df.loc[j, 'Pickup location']:
                model += detour_out[j] >= x_out[i, j]

    # 5. Inbound Capacity & Detours
    for j in drivers_in:
        model += lpSum([x_in[i, j] for i in people_in]) <= int(df.loc[j, 'Capacity']) * x_in[j, j]
        model += detour_in[j] <= x_in[j, j]
        if df.loc[j, 'Type'] == 'VolIn': model += x_in[j, j] == 1  # VolIn MUST drive

        for i in people_in:
            if df.loc[i, 'Dropoff location'] != df.loc[j, 'Dropoff location']:
                model += detour_in[j] >= x_in[i, j]

    # 6. Track same-car matching to apply the bonus
    for i in reg_people:
        for j in reg_drivers:
            model += same_car[i, j] <= x_out[i, j]
            model += same_car[i, j] <= x_in[i, j]

    model.solve(PULP_CBC_CMD(msg=0))

    if model.status == 1:
        res_out, res_in = [], []

        for j in drivers_out:
            if x_out[j, j].varValue == 1:
                passengers = [df.loc[i, 'Name'] for i in people_out if x_out[i, j].varValue == 1 and i != j]
                res_out.append({
                    'Driver': df.loc[j, 'Name'],
                    'Passengers': ", ".join(passengers),
                    'Detour': bool(detour_out[j].varValue)
                })

        for j in drivers_in:
            if x_in[j, j].varValue == 1:
                passengers = [df.loc[i, 'Name'] for i in people_in if x_in[i, j].varValue == 1 and i != j]
                res_in.append({
                    'Driver': df.loc[j, 'Name'],
                    'Passengers': ", ".join(passengers),
                    'Detour': bool(detour_in[j].varValue)
                })

        true_cost = value(total_cost_out) + value(total_cost_in)
        return pd.DataFrame(res_out), pd.DataFrame(res_in), true_cost

    return None, None, "Infeasible or Unbounded"

def build_excel_bytes(res_out_df, res_in_df, df_source):
    pref_pick_lookup = df_source.set_index("Name")["Pickup location"].to_dict()
    pref_drop_lookup = df_source.set_index("Name")["Dropoff location"].to_dict()

    wb = Workbook()

    def fill_sheet(ws, res_df, lookup_dict):
        ws.column_dimensions["A"].width = 28
        current_row = 1
        for _, row in res_df.iterrows():
            driver_name = row["Driver"]
            passengers = [p.strip() for p in row["Passengers"].split(",")] if row["Passengers"] else []
            pref = lookup_dict.get(driver_name, "Unknown")
            actual = actual_location(pref, row["Detour"])
            fill_hex = LEAM_COLOUR if actual == "Leamington Spa" else CAMPUS_COLOUR

            cell = ws.cell(row=current_row, column=1, value=driver_name)
            cell.fill = PatternFill("solid", start_color=fill_hex)
            cell.font = Font(name="Arial", bold=True, size=10)
            current_row += 1

            for pax in passengers:
                cell = ws.cell(row=current_row, column=1, value=pax)
                cell.font = Font(name="Arial", size=10)
                current_row += 1
            current_row += 1

    # Generate Two independent sheets inside the Excel Document
    ws_out = wb.active
    ws_out.title = "Outbound Rota"
    fill_sheet(ws_out, res_out_df, pref_pick_lookup)

    ws_in = wb.create_sheet(title="Inbound Rota")
    fill_sheet(ws_in, res_in_df, pref_drop_lookup)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()

# ── Streamlit UI ─────────────────────────────────────────────────────────────

def render_rota(res_df, df_source, direction):
    pref_lookup = df_source.set_index("Name")["Pickup location" if direction == "out" else "Dropoff location"].to_dict()
    for _, row in res_df.iterrows():
        driver = row["Driver"]
        passengers = [p.strip() for p in row["Passengers"].split(",")] if row["Passengers"] else []

        pref = pref_lookup.get(driver, "Unknown")
        actual = actual_location(pref, row["Detour"])
        colour = "#DE9D9B" if actual == "Leamington Spa" else "#AAC0F0"

        st.markdown(
            f'<div style="background:{colour};padding:6px 10px;border-radius:4px;'
            f'font-weight:bold;margin-bottom:2px;">{driver}</div>',
            unsafe_allow_html=True
        )
        for pax in passengers:
            st.markdown(
                f'<div style="padding:4px 10px;margin-bottom:2px;">{pax}</div>',
                unsafe_allow_html=True
            )
        st.markdown("<div style='margin-bottom:12px'></div>", unsafe_allow_html=True)


st.set_page_config(page_title="Rowing Transport Solver", page_icon="🚣", layout="wide") # Added 'wide' layout 

st.title("Rowing Transport Solver")
st.markdown("Upload the session CSV to generate an optimised two-way car rota.")

uploaded_file = st.file_uploader("Upload CSV", type="csv")

if uploaded_file:
    try:
        df_raw = load_and_validate(uploaded_file)

        leam_count   = (df_raw['Pickup location'] == 'Leamington Spa').sum()
        campus_count = (df_raw['Pickup location'] == 'Campus').sum()
        drivers_count = (df_raw['Capacity'] > 0).sum()
        total_capacity = int(df_raw['Capacity'].sum())
        total_people = len(df_raw)

        def stat_box(label, value):
            return (f'<div style="background:#f0f2f6;border-radius:6px;padding:12px 16px;text-align:center;">'
                    f'<div style="font-size:13px;color:#555;margin-bottom:4px;">{label}</div>'
                    f'<div style="font-size:24px;font-weight:600;">{value}</div></div>')

        col1, col2, col3 = st.columns(3)
        col1.markdown(stat_box("Total members", total_people), unsafe_allow_html=True)
        col2.markdown(stat_box("Drivers", int(drivers_count)), unsafe_allow_html=True)
        col3.markdown(stat_box("Total capacity", total_capacity), unsafe_allow_html=True)

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        col4, col5 = st.columns(2)
        col4.markdown(stat_box("From Leamington Spa", int(leam_count)), unsafe_allow_html=True)
        col5.markdown(stat_box("From Campus", int(campus_count)), unsafe_allow_html=True)

        if total_capacity < total_people:
            shortfall = total_people - total_capacity
            num_vol = math.ceil(shortfall / 4.0)
            st.warning(f"Capacity shortfall of {shortfall} — {num_vol} volunteer driver(s) will be needed each way.")

        df, _ = inject_volunteers(df_raw)

        st.divider()

        if st.button("Run optimiser", type="primary"):
            with st.spinner("Solving separate Outbound & Inbound models..."):
                res_out_df, res_in_df, total_cost = solve_transport_model(df)

            if res_out_df is None:
                st.error(f"Solver failed: {total_cost}")
            else:
                st.success(f"Optimal solution found — total return cost £{total_cost:.2f}")

                # ── Output two columns for the split rotas
                rota_col1, rota_col2 = st.columns(2)

                with rota_col1:
                    st.subheader("Outbound (To Boathouse)")
                    render_rota(res_out_df, df, "out")

                with rota_col2:
                    st.subheader("Inbound (To Home)")
                    render_rota(res_in_df, df, "in")

                # Handle multi-sheet Excel Generation
                excel_bytes = build_excel_bytes(res_out_df, res_in_df, df)
                st.download_button(
                    label="Download 2-Way Excel rota",
                    data=excel_bytes,
                    file_name="transport_rota.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

                st.divider()
                st.markdown(
                    '<div style="display:flex;gap:16px;align-items:center;margin-bottom:8px;">'
                    '<div style="display:flex;align-items:center;gap:6px;">'
                    '<div style="width:16px;height:16px;border-radius:3px;background:#DE9D9B;"></div>'
                    '<span style="font-size:13px;">Leamington Spa</span></div>'
                    '<div style="display:flex;align-items:center;gap:6px;">'
                    '<div style="width:16px;height:16px;border-radius:3px;background:#AAC0F0;"></div>'
                    '<span style="font-size:13px;">Campus</span></div>'
                    '</div>',
                    unsafe_allow_html=True
                )
                if any(df['Type'].str.startswith('Vol')):
                    st.caption("Volunteer drivers only drive in one direction. Regular drivers are kept to the same car where cost-effective.")

    except Exception as e:
        st.error(f"Error: {e}")