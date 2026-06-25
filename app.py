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
    """Load CSV and validate columns only — no volunteer injection."""
    df = pd.read_csv(data_csv)
    df = df.dropna(subset=['Name'])
    df['Capacity'] = df['Capacity'].astype(int)
    df['Name'] = df['Name'].astype(str)

    required = {'Name', 'Pickup location', 'Dropoff location', 'Capacity'}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing columns: {required - set(df.columns)}")

    return df


def inject_volunteers(df):
    """Add volunteer drivers if capacity is short, placed at the location with most unmet demand."""
    total_people = len(df)
    total_capacity = df['Capacity'].sum()

    num_volunteers = 0
    if total_capacity < total_people:
        shortfall = total_people - total_capacity
        num_volunteers = math.ceil(shortfall / 4.0)

        volunteer_rows = [{
            'Name': f'Volunteer Driver {k+1}',
            'Pickup location': 'Leamington Spa',
            'Dropoff location': 'Leamington Spa',
            'Capacity': 5
        } for k in range(num_volunteers)]

        df = pd.concat([df, pd.DataFrame(volunteer_rows)], ignore_index=True)

    return df, num_volunteers


def prepare_transport_data(data_csv):
    """Full pipeline: load, validate, inject volunteers. Used by notebook."""
    df = load_and_validate(data_csv)
    df, _ = inject_volunteers(df)
    return df


def actual_pickup_location(preferred_location, pick_detour):
    """The location a driver actually collects from, accounting for detours."""
    if pick_detour:
        return 'Campus' if preferred_location == 'Leamington Spa' else 'Leamington Spa'
    return preferred_location


def solve_transport_model(df, leg_costs=standard_leg_costs):
    people = df.index.tolist()
    drivers = df[df['Capacity'] > 0].index.tolist()

    def get_other_loc(loc):
        return 'Campus' if loc == 'Leamington Spa' else 'Leamington Spa'

    model = LpProblem("RowingTransport_Packing", LpMinimize)

    x = LpVariable.dicts("assign", ((i, j) for i in people for j in drivers), cat='Binary')
    extra_pick = LpVariable.dicts("detour_pick", drivers, cat='Binary')
    extra_drop = LpVariable.dicts("detour_drop", drivers, cat='Binary')

    total_cost = 0
    for j in drivers:
        pref_pick = df.loc[j, 'Pickup location']
        pref_drop = df.loc[j, 'Dropoff location']
        other_pick = get_other_loc(pref_pick)
        other_drop = get_other_loc(pref_drop)

        base_cost = (leg_costs[(pref_pick, 'Boathouse')] + leg_costs[('Boathouse', pref_drop)])
        detour_pick_cost = (leg_costs[(pref_pick, other_pick)] + leg_costs[(other_pick, 'Boathouse')] - leg_costs[(pref_pick, 'Boathouse')])
        detour_drop_cost = (leg_costs[('Boathouse', other_drop)] + leg_costs[(other_drop, pref_drop)] - leg_costs[('Boathouse', pref_drop)])

        total_cost += base_cost * x[j, j] + detour_pick_cost * extra_pick[j] + detour_drop_cost * extra_drop[j]

    model += total_cost

    for i in people: model += lpSum([x[i, j] for j in drivers]) == 1
    for j in drivers:
        model += lpSum([x[i, j] for i in people]) <= int(df.loc[j, 'Capacity']) * x[j, j]
        for i in people:
            if df.loc[i, 'Pickup location'] != df.loc[j, 'Pickup location']: model += extra_pick[j] >= x[i, j]
            if df.loc[i, 'Dropoff location'] != df.loc[j, 'Dropoff location']: model += extra_drop[j] >= x[i, j]
        model += extra_pick[j] <= x[j, j]
        model += extra_drop[j] <= x[j, j]
        if str(df.loc[j, 'Name']).startswith('Volunteer Driver'): model += x[j, j] == 1

    model.solve(PULP_CBC_CMD(msg=0))

    if model.status == 1:
        results = []
        for j in drivers:
            if x[j, j].varValue == 1:
                passengers = [df.loc[i, 'Name'] for i in people if x[i, j].varValue == 1 and i != j]
                results.append({
                    'Driver': df.loc[j, 'Name'],
                    'Passengers': ", ".join(passengers),
                    'Pick Detour': bool(extra_pick[j].varValue),
                    'Drop Detour': bool(extra_drop[j].varValue)
                })
        return pd.DataFrame(results), value(model.objective)
    return None, "Infeasible or Unbounded"


def build_excel_bytes(result_df, df_source):
    pref_lookup = df_source.set_index("Name")["Pickup location"].to_dict()

    wb = Workbook()
    ws = wb.active
    ws.title = "Transport Rota"
    ws.column_dimensions["A"].width = 28

    current_row = 1

    for _, row in result_df.iterrows():
        driver_name = row["Driver"]
        passengers = [p.strip() for p in row["Passengers"].split(",")] if row["Passengers"] else []

        # Colour by actual pickup location, not preferred
        pref = pref_lookup.get(driver_name, "Unknown")
        actual = actual_pickup_location(pref, row["Pick Detour"])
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

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()

# ── Streamlit UI ─────────────────────────────────────────────────────────────

st.set_page_config(page_title="Rowing Transport Solver", page_icon="🚣")

st.title("Rowing Transport Solver")
st.markdown("Upload the session CSV to generate an optimised car rota.")

uploaded_file = st.file_uploader("Upload CSV", type="csv")

if uploaded_file:
    try:
        # Load real data only for stats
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

        # Warn if volunteers needed
        if total_capacity < total_people:
            shortfall = total_people - total_capacity
            num_vol = math.ceil(shortfall / 4.0)
            st.warning(f"Capacity shortfall of {shortfall} — {num_vol} additional volunteer driver(s) will be added.")

        # Now inject volunteers for solving
        df, _ = inject_volunteers(df_raw)

        st.divider()

        if st.button("Run optimiser", type="primary"):
            with st.spinner("Solving..."):
                result_df, total_cost = solve_transport_model(df)

            if result_df is None:
                st.error(f"Solver failed: {total_cost}")
            else:
                st.success(f"Optimal solution found — total cost £{total_cost:.2f}")

                st.subheader("Rota")
                pref_lookup = df.set_index("Name")["Pickup location"].to_dict()

                for _, row in result_df.iterrows():
                    driver = row["Driver"]
                    passengers = [p.strip() for p in row["Passengers"].split(",")] if row["Passengers"] else []

                    pref = pref_lookup.get(driver, "Unknown")
                    actual = actual_pickup_location(pref, row["Pick Detour"])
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

                excel_bytes = build_excel_bytes(result_df, df)
                st.download_button(
                    label="Download Excel rota",
                    data=excel_bytes,
                    file_name="transport_rota.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

                st.divider()
                st.markdown(
                    '<div style="display:flex;gap:16px;align-items:center;margin-bottom:8px;">'
                    '<div style="display:flex;align-items:center;gap:6px;">'
                    '<div style="width:16px;height:16px;border-radius:3px;background:#DE9D9B;"></div>'
                    '<span style="font-size:13px;">Leamington Spa pickup</span></div>'
                    '<div style="display:flex;align-items:center;gap:6px;">'
                    '<div style="width:16px;height:16px;border-radius:3px;background:#AAC0F0;"></div>'
                    '<span style="font-size:13px;">Campus pickup</span></div>'
                    '</div>',
                    unsafe_allow_html=True
                )
                if any(row["Driver"].startswith("Volunteer Driver") for _, row in result_df.iterrows()):
                    st.caption("Volunteer drivers are assumed to travel from Leamington Spa for cost purposes. Their colour reflects the actual pickup location assigned by the optimiser.")

    except Exception as e:
        st.error(f"Error: {e}")
