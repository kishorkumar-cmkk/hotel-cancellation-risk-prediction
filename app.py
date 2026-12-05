
import streamlit as st
import pandas as pd
import pickle
import pycountry
from pathlib import Path
from datetime import date
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Hotel Booking Cancellation Risk Prediction",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_components():
    model = XGBClassifier()
    model.load_model(str(BASE_DIR / "hotel_cancellation_model_e.json"))

    with open(BASE_DIR / "hotel_preprocessor_e.pkl", "rb") as file:
        preprocessor = pickle.load(file)

    with open(BASE_DIR / "cancellation_threshold_e.pkl", "rb") as file:
        threshold = pickle.load(file)

    with open(BASE_DIR / "model_e_features.pkl", "rb") as file:
        features = pickle.load(file)

    return model, preprocessor, threshold, features


try:
    model, preprocessor, threshold, features = load_components()
except Exception as error:
    st.error("Unable to load the prediction components.")
    st.exception(error)
    st.stop()


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp {
    background: #101114;
    color: #f1f0ed;
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: #101114;
}

[data-testid="stAppViewContainer"] {
    background: #101114;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4, p, label, span, div {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3 {
    color: #f5f1e8 !important;
}

p, label {
    color: #c3c1bc;
}

[data-testid="stSidebar"] {
    background: #17181c;
    border-right: 1px solid #303036;
}

[data-testid="stSidebar"] * {
    color: #e9e5dc !important;
}

.sidebar-brand {
    font-family: 'Playfair Display', serif;
    font-size: 25px;
    color: #d6b879;
    font-weight: 600;
}

.sidebar-caption {
    color: #85858b;
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.sidebar-info {
    background: #222329;
    border: 1px solid #383940;
    border-radius: 12px;
    padding: 15px;
    margin-top: 15px;
}

.hero {
    background: linear-gradient(115deg, #202126, #17181c 65%, #28231b);
    border: 1px solid #3a3630;
    border-radius: 18px;
    padding: 35px 38px;
    margin-bottom: 28px;
}

.eyebrow {
    color: #d6b879;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 38px;
    line-height: 1.2;
    color: #f4eee2;
    margin-top: 12px;
    margin-bottom: 10px;
}

.hero-description {
    color: #aaa9a5;
    font-size: 15px;
    max-width: 700px;
    line-height: 1.7;
}

.section-heading {
    color: #d6b879;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin: 15px 0 18px 0;
}

div[data-testid="stForm"] {
    background: #191a1f;
    border: 1px solid #34353c;
    border-radius: 16px;
    padding: 25px;
}

div[data-testid="stForm"] label {
    color: #d7d5cf !important;
    font-size: 13px;
}

div[data-baseweb="select"] > div {
    background: #25262c !important;
    border-color: #414149 !important;
    color: #f1f0ed !important;
    border-radius: 8px !important;
}

div[data-baseweb="input"] > div {
    background: #25262c !important;
    border-color: #414149 !important;
    color: #f1f0ed !important;
    border-radius: 8px !important;
}

input {
    color: #f1f0ed !important;
}

[data-testid="stDateInput"] input {
    color: #f1f0ed !important;
}

div[data-baseweb="select"] span {
    color: #f1f0ed !important;
}

[data-testid="stForm"] [data-testid="stMarkdownContainer"] p {
    color: #d6b879 !important;
}

.stButton > button,
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(110deg, #d6b879, #b89451);
    color: #17181c !important;
    border: none;
    border-radius: 9px;
    min-height: 48px;
    font-weight: 700;
    letter-spacing: 0.3px;
    transition: 0.2s;
}

.stButton > button:hover,
[data-testid="stFormSubmitButton"] button:hover {
    background: #e5ca91;
    color: #111 !important;
    border: none;
}

[data-testid="stMetric"] {
    background: #1b1c21;
    border: 1px solid #383940;
    border-radius: 13px;
    padding: 20px;
}

[data-testid="stMetricLabel"] {
    color: #aaa9a5 !important;
}

[data-testid="stMetricValue"] {
    color: #e2c58a !important;
}

.result-panel {
    background: linear-gradient(135deg, #202126, #191a1f);
    border: 1px solid #45403a;
    border-radius: 16px;
    padding: 27px;
    margin-top: 15px;
}

.result-label {
    color: #aaa9a5;
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.result-number {
    font-family: 'Playfair Display', serif;
    color: #e2c58a;
    font-size: 48px;
    font-weight: 600;
    margin: 8px 0;
}

.result-description {
    color: #b6b4ae;
    font-size: 14px;
}

.risk-high {
    color: #ff8989;
    background: #3a2225;
    border: 1px solid #744047;
    border-radius: 9px;
    padding: 14px 17px;
    font-weight: 600;
}

.risk-medium {
    color: #f1cc7d;
    background: #39301e;
    border: 1px solid #705c32;
    border-radius: 9px;
    padding: 14px 17px;
    font-weight: 600;
}

.risk-low {
    color: #8dd5ac;
    background: #1d352b;
    border: 1px solid #37664d;
    border-radius: 9px;
    padding: 14px 17px;
    font-weight: 600;
}

.footer {
    border-top: 1px solid #34353c;
    margin-top: 45px;
    padding-top: 20px;
    color: #77777d;
    font-size: 12px;
    text-align: center;
}

hr {
    border-color: #34353c !important;
}

.stProgress > div > div > div > div {
    background-color: #d6b879;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">Hotel Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">Hotel Booking Cancellation Risk Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### Cancellation Predictor")
    st.write("An intelligent system for estimating hotel booking cancellation risk.")

    st.markdown("---")

    st.markdown("**MODEL INFORMATION**")

    st.markdown(
        '<div class="sidebar-info">'
        '<div style="color:#d6b879;font-size:12px;">ALGORITHM</div>'
        '<div style="font-size:16px;font-weight:600;margin-top:5px;">XGBoost – Model E</div>'
        '<br>'
        '<div style="color:#d6b879;font-size:12px;">DECISION THRESHOLD</div>'
        '<div style="font-size:20px;font-weight:600;margin-top:5px;">40%</div>'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.caption("Hotel Booking Cancellation Risk Prediction")


st.markdown("""
<div class="hero">
    <div class="eyebrow">Hotel Analytics • Predictive Intelligence</div>
    <div class="hero-title">Booking Cancellation<br>Risk Prediction</div>
    <div class="hero-description">
        Evaluate booking information using machine learning and identify
        reservations that may be at risk of cancellation.
    </div>
</div>
""", unsafe_allow_html=True)


st.markdown(
    '<div class="section-heading">Reservation Information</div>',
    unsafe_allow_html=True
)


country_options = sorted(
    [(country.name, country.alpha_3) for country in pycountry.countries],
    key=lambda item: item[0]
)

default_country = next(
    (item for item in country_options if item[1] == "PRT"),
    country_options[0]
)


with st.form("booking_form"):

    st.markdown("#### 01 / Hotel & Arrival")

    col1, col2, col3 = st.columns(3)

    with col1:
        hotel = st.selectbox(
            "Hotel Type",
            ["City Hotel", "Resort Hotel"]
        )

    with col2:
        arrival_date = st.date_input(
            "Expected Arrival Date",
            value=date.today(),
            min_value=date.today(),
            max_value=date(2035, 12, 31)
        )

    with col3:
        lead_time = st.number_input(
            "Booking Lead Time (Days)",
            min_value=0,
            max_value=2000,
            value=30
        )

    st.markdown("---")
    st.markdown("#### 02 / Guest Profile")

    col1, col2, col3 = st.columns(3)

    with col1:
        adults = st.number_input(
            "Adults",
            min_value=0,
            max_value=10,
            value=2
        )

    with col2:
        children = st.number_input(
            "Children",
            min_value=0,
            max_value=10,
            value=0
        )

    with col3:
        babies = st.number_input(
            "Babies",
            min_value=0,
            max_value=5,
            value=0
        )

    col1, col2 = st.columns(2)

    with col1:
        country_selection = st.selectbox(
            "Guest Country",
            country_options,
            index=country_options.index(default_country),
            format_func=lambda item: item[0]
        )

    with col2:
        customer_type = st.selectbox(
            "Customer Type",
            ["Transient", "Transient-Party", "Contract", "Group"]
        )

    is_repeated_guest = st.selectbox(
        "Returning Guest",
        ["No", "Yes"]
    )

    st.markdown("---")
    st.markdown("#### 03 / Length of Stay")

    col1, col2 = st.columns(2)

    with col1:
        weekend_nights = st.number_input(
            "Weekend Nights",
            min_value=0,
            max_value=20,
            value=1
        )

    with col2:
        weekday_nights = st.number_input(
            "Weekday Nights",
            min_value=0,
            max_value=30,
            value=2
        )

    st.markdown("---")
    st.markdown("#### 04 / Booking Characteristics")

    col1, col2, col3 = st.columns(3)

    with col1:
        meal = st.selectbox(
            "Meal Plan",
            ["BB", "HB", "SC", "FB", "Undefined"]
        )

    with col2:
        market_segment = st.selectbox(
            "Market Segment",
            [
                "Online TA",
                "Offline TA/TO",
                "Direct",
                "Groups",
                "Corporate",
                "Complementary",
                "Aviation",
                "Undefined"
            ]
        )

    with col3:
        distribution_channel = st.selectbox(
            "Distribution Channel",
            ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        reserved_room_type = st.selectbox(
            "Reserved Room Type",
            ["A", "D", "E", "F", "G", "B", "C", "H", "P"]
        )

    with col2:
        deposit_type = st.selectbox(
            "Deposit Type",
            ["No Deposit", "Non Refund", "Refundable"]
        )

    with col3:
        adr = st.number_input(
            "Average Daily Rate (ADR)",
            min_value=0.0,
            max_value=1000.0,
            value=100.0,
            step=5.0
        )

    st.markdown("---")
    st.markdown("#### 05 / Booking History & Requests")

    col1, col2 = st.columns(2)

    with col1:
        previous_cancellations = st.number_input(
            "Previous Cancellations",
            min_value=0,
            max_value=100,
            value=0
        )

        previous_bookings_not_canceled = st.number_input(
            "Previous Successful Bookings",
            min_value=0,
            max_value=100,
            value=0
        )

    with col2:
        required_car_parking_spaces = st.number_input(
            "Required Parking Spaces",
            min_value=0,
            max_value=5,
            value=0
        )

        total_of_special_requests = st.number_input(
            "Total Special Requests",
            min_value=0,
            max_value=10,
            value=0
        )

    st.markdown("---")

    predict_button = st.form_submit_button(
        "✦  ANALYZE CANCELLATION RISK",
        use_container_width=True
    )


if predict_button:

    if adults + children + babies == 0:
        st.error("Please enter at least one guest.")
        st.stop()

    if weekend_nights + weekday_nights == 0:
        st.error("Please enter at least one night of stay.")
        st.stop()

    country_code = country_selection[1]

    total_nights = weekend_nights + weekday_nights
    total_guests = adults + children + babies
    is_family = int(children > 0 or babies > 0)
    repeated_guest_value = 1 if is_repeated_guest == "Yes" else 0

    input_data = {
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_month": arrival_date.strftime("%B"),
        "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": weekday_nights,
        "adults": adults,
        "children": children,
        "babies": babies,
        "is_repeated_guest": repeated_guest_value,
        "previous_cancellations": previous_cancellations,
        "previous_bookings_not_canceled": previous_bookings_not_canceled,
        "country": country_code,
        "meal": meal,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "reserved_room_type": reserved_room_type,
        "deposit_type": deposit_type,
        "customer_type": customer_type,
        "adr": adr,
        "required_car_parking_spaces": required_car_parking_spaces,
        "total_of_special_requests": total_of_special_requests,
        "total_nights": total_nights,
        "total_guests": total_guests,
        "is_family": is_family
    }

    input_df = pd.DataFrame([input_data])

    numerical_features = features["numerical_features"]
    categorical_features = features["categorical_features"]

    expected_features = numerical_features + categorical_features
    input_df = input_df[expected_features]

    try:
        transformed_data = preprocessor.transform(input_df)
        cancellation_probability = model.predict_proba(transformed_data)[0][1]

        prediction = int(cancellation_probability >= threshold)

        st.markdown("---")

        st.markdown(
            '<div class="section-heading">Prediction Analysis</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Cancellation Probability",
                f"{cancellation_probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Decision Threshold",
                f"{threshold * 100:.0f}%"
            )

        with col3:
            st.metric(
                "Total Guests",
                total_guests
            )

        st.markdown('<div class="result-panel">', unsafe_allow_html=True)

        if prediction == 1:
            st.markdown(
                '<div class="result-label">Model Assessment</div>'
                '<div class="result-number">Cancellation Risk Detected</div>'
                '<div class="result-description">The booking has been classified as being at risk of cancellation.</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="result-label">Model Assessment</div>'
                '<div class="result-number">Booking Likely Retained</div>'
                '<div class="result-description">The booking has been classified as likely to be retained.</div>',
                unsafe_allow_html=True
            )

        st.markdown("</div>", unsafe_allow_html=True)

        if cancellation_probability < 0.30:
            st.markdown(
                '<div class="risk-low">LOW RISK — Lower estimated cancellation probability</div>',
                unsafe_allow_html=True
            )
        elif cancellation_probability < 0.60:
            st.markdown(
                '<div class="risk-medium">MEDIUM RISK — Moderate estimated cancellation probability</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="risk-high">HIGH RISK — Higher estimated cancellation probability</div>',
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Cancellation Probability Indicator**")
        st.progress(float(cancellation_probability))

        st.caption(
            "The prediction is an estimate based on historical hotel booking data. "
            "Actual cancellation behaviour may differ."
        )

    except Exception as error:
        st.error("An error occurred while generating the prediction.")
        st.exception(error)


st.markdown("""
<div class="footer">
    HOTEL BOOKING CANCELLATION RISK PREDICTION
</div>
""", unsafe_allow_html=True)
