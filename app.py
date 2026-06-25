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

# ── Core functions (unchanged from notebook) ─────────────────────────────────

def prepare_transport_data(data_csv):
    df = pd.read_csv(data_csv)
    df = df.dropna(subset=['Name'])
    df['Capacity'] = df['Capacity'].astype(int)
    df['Name'] = df['Name'].astype(str)

    required = {'Name', 'Pickup location', 'Dropoff location', 'Capacity'}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing columns: {required - set(df.columns)}")

    total_people = len(df)
    total_capacity = df['Capacity'].sum()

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

    return df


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
    loc_lookup = df_source.set_index("Name")["Pickup location"].to_dict()

    wb = Workbook()
    ws = wb.active
    ws.title = "Transport Rota"
    ws.column_dimensions["A"].width = 28

    current_row = 1

    for _, row in result_df.iterrows():
        driver_name = row["Driver"]
        passengers = [p.strip() for p in row["Passengers"].split(",")] if row["Passengers"] else []

        pickup = loc_lookup.get(driver_name, "Unknown")
        fill_hex = LEAM_COLOUR if pickup == "Leamington Spa" else CAMPUS_COLOUR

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
        df = prepare_transport_data(uploaded_file)

        leam_count  = (df['Pickup location'] == 'Leamington Spa').sum()
        campus_count = (df['Pickup location'] == 'Campus').sum()
        drivers_count = (df['Capacity'] > 0).sum()

        col1, col2, col3 = st.columns(3)
        col1.metric("Total members", len(df))
        col2.metric("Drivers", int(drivers_count))
        col3.metric("Total capacity", int(df['Capacity'].sum()))

        col4, col5 = st.columns(2)
        col4.metric("From Leamington Spa", int(leam_count),
                    delta=None, delta_color="off",
                    help="Leamington Spa pickups")
        col5.metric("From Campus", int(campus_count),
                    delta=None, delta_color="off",
                    help="Campus pickups")

        st.divider()

        if st.button("Run optimiser", type="primary"):
            with st.spinner("Solving..."):
                result_df, total_cost = solve_transport_model(df)

            if result_df is None:
                st.error(f"Solver failed: {total_cost}")
            else:
                st.success(f"Optimal solution found — total cost £{total_cost:.2f}")

                st.subheader("Rota")
                for _, row in result_df.iterrows():
                    driver = row["Driver"]
                    passengers = [p.strip() for p in row["Passengers"].split(",")] if row["Passengers"] else []
                    pickup = df.set_index("Name")["Pickup location"].get(driver, "Unknown")
                    colour = "#DE9D9B" if pickup == "Leamington Spa" else "#AAC0F0"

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

    except Exception as e:
        st.error(f"Error: {e}")
