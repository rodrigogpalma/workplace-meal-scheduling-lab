from datetime import datetime
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

from src.domain.models import (
    AdminDecision,
    AdminFeedbackRecord,
    CompanyProfile,
    RestaurantCandidate,
    WeeklySchedule,
)
from src.classification.adapter import TypeSafeClassifierAdapter
from src.providers.fixture_provider import (
    FixtureRestaurantProvider,
    load_default_company_profile,
)
from src.providers.google_places import GooglePlacesRestaurantProvider
from src.scheduling.constraints import ConstraintFilter
from src.ranking.engine import RankingEngine, RankingWeights
from src.scheduling.scheduler import WeeklyScheduler, NoFeasibleCandidatesError
from src.feedback.repository import FeedbackRepository, create_isolated_session_db_path
from src.feedback.synthetic import SyntheticFeedbackGenerator
from src.evaluation.calculator import MetricsCalculator
from src.ml.experiment import AcceptanceExperiment
try:
    from app.ui_helpers import (
        build_alternative_card_html,
        build_markdown_table,
        build_recommendation_card_html,
    )
except ImportError:
    from ui_helpers import (
        build_alternative_card_html,
        build_markdown_table,
        build_recommendation_card_html,
    )

# Page Configuration
st.set_page_config(
    page_title="Meal Scheduling Optimizer Lab",
    page_icon="🍱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .rec-card {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .alt-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    .badge-synth {
        background-color: #FEF3C7;
        color: #92400E;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 4px;
        margin-left: 6px;
    }
    .badge-public {
        background-color: #E0E7FF;
        color: #3730A3;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 4px;
        margin-left: 6px;
    }
    .badge-warn {
        background-color: #FEE2E2;
        color: #991B1B;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 4px;
        margin-left: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_table(rows: list[dict]) -> None:
    """Render a table natively using Markdown to eliminate binary pandas C-extension dependencies."""
    if not rows:
        st.info("No records to display.")
        return
    st.markdown(build_markdown_table(rows))


# Initialize Session State & Singletons
default_company = load_default_company_profile()
if "repo" not in st.session_state:
    st.session_state.repo = FeedbackRepository(db_path=create_isolated_session_db_path())
if "classifier" not in st.session_state:
    st.session_state.classifier = TypeSafeClassifierAdapter()
if "synth_gen" not in st.session_state:
    st.session_state.synth_gen = SyntheticFeedbackGenerator(seed=42)
if "calc" not in st.session_state:
    st.session_state.calc = MetricsCalculator(st.session_state.repo)

# Sidebar: Controls & Navigation
with st.sidebar:
    st.markdown("### ⚙️ System Controls")

    provider_choice = st.radio(
        "Candidate Provider",
        options=["Fixture (Deterministic Default)", "Google Places (API Key)"],
        index=0,
        help="Fixture mode runs with zero credentials. Google Places queries public live data if credentials are configured.",
    )

    st.markdown("---")
    st.markdown("### 🏢 Meal Plan Config")
    company_name = st.text_input("Company Name", value=default_company.name)
    subsidy = st.number_input(
        "Employee Subsidy ($/meal)",
        min_value=10.0,
        max_value=50.0,
        value=float(default_company.subsidy_per_employee),
        step=1.0,
    )
    budget_max = st.number_input(
        "Max Budget per Meal ($)",
        min_value=15.0,
        max_value=70.0,
        value=float(default_company.budget_max_per_meal),
        step=1.0,
    )
    employee_count = st.number_input(
        "Headcount (Informational / Future Budget Scaling)",
        min_value=10,
        max_value=500,
        value=int(default_company.employee_count),
        step=5,
        help="Informational attribute; candidate ranking does not yet scale constraints by headcount.",
    )
    max_radius = st.slider(
        "Max Delivery Radius (km)",
        min_value=2.0,
        max_value=25.0,
        value=float(default_company.max_distance_km),
        step=0.5,
    )
    min_rating = st.slider(
        "Minimum Rating Threshold",
        min_value=3.0,
        max_value=4.8,
        value=float(default_company.min_rating),
        step=0.1,
    )
    st.caption("ℹ️ *Repetition: The scheduler avoids repeats within the 5-day week and applies repetition penalties; true multi-week 14-day date-aware tracking is not yet implemented.*")

    st.markdown("---")
    st.markdown("### ⚖️ Ranking Weights")
    st.caption("Linear positive weights are normalized to sum to 1.0, preventing score saturation. Repetition penalty is explicitly subtractive.")
    w_rating = st.slider("Rating Quality Weight", 0.0, 0.5, 0.20, 0.05)
    w_cuisine = st.slider("Cuisine Preference Weight", 0.0, 0.5, 0.15, 0.05)
    w_distance = st.slider("Distance Fit Weight", 0.0, 0.5, 0.15, 0.05)
    w_price = st.slider("Price Fit Weight", 0.0, 0.5, 0.15, 0.05)
    w_dietary = st.slider("Dietary Coverage Weight", 0.0, 0.5, 0.15, 0.05)

    with st.expander("🛠️ Fixed / Advanced Weights", expanded=False):
        st.markdown("**Fixed Auxiliary Weights** (normalized with active weights):")
        st.text("- Rating Confidence: 0.10 (fixed)")
        st.text("- Historical Acceptance: 0.10 (fixed)")
        st.text("- Diversity Bonus: 0.05 (fixed)")
        st.markdown("**Subtractive Penalties** (applied after positive normalization):")
        st.text("- Repetition Penalty: 0.20 (explicit subtraction)")

    # Build RankingWeights model
    ranking_weights = RankingWeights(
        distance_fit=w_distance,
        rating_quality=w_rating,
        rating_confidence=0.10,
        price_fit=w_price,
        cuisine_preference_fit=w_cuisine,
        dietary_coverage=w_dietary,
        historical_acceptance=0.10,
        diversity_bonus=0.05,
        repetition_penalty=0.20,
    )

    try:
        norm_weights = ranking_weights.normalized_positive_weights()
        st.markdown("---")
        st.markdown("#### 📐 Normalized Positive Weights (Sum = 100%)")
        norm_display = [
            {"Factor": k, "Normalized Weight": f"{v * 100:.1f}%"}
            for k, v in norm_weights.items()
        ]
        render_table(norm_display)
    except ValueError as ve:
        st.error(str(ve))

# Build Company Profile from fixture defaults + interactive sidebar overrides
company = CompanyProfile(
    company_id=default_company.company_id,
    name=company_name,
    office_lat=default_company.office_lat,
    office_lng=default_company.office_lng,
    employee_count=employee_count,
    subsidy_per_employee=subsidy,
    budget_max_per_meal=budget_max,
    delivery_days=list(default_company.delivery_days),
    delivery_time=default_company.delivery_time,
    cuisine_preferences=list(default_company.cuisine_preferences),
    dietary_targets=list(default_company.dietary_targets),
    max_distance_km=max_radius,
    repetition_window_days=default_company.repetition_window_days,
    min_rating=min_rating,
    min_user_ratings_count=default_company.min_user_ratings_count,
)

ranking_engine = RankingEngine(weights=ranking_weights)
scheduler = WeeklyScheduler(ranking_engine=ranking_engine)

# Header
st.markdown('<div class="main-header">🍱 Meal Scheduling Optimizer Lab</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">'
    'Workplace meal rotation engine: upstream constraint filtering, normalized transparent ranking, '
    'Admin human-in-the-loop overrides, and empirical feedback loops.'
    '</div>',
    unsafe_allow_html=True,
)

# Tabs
tab_schedule, tab_candidates, tab_metrics, tab_ml, tab_about = st.tabs(
    [
        "📅 Weekly Rotation & Overrides",
        "🏪 Restaurant Pool & Constraints",
        "📊 Feedback & Performance Metrics",
        "🧪 ML Acceptance Experiment",
        "📖 Evidence & Assumptions",
    ]
)

# Retrieve Candidates
if "Google Places" in provider_choice:
    if "google_provider" not in st.session_state:
        st.session_state.google_provider = GooglePlacesRestaurantProvider(
            classifier=st.session_state.classifier
        )
    provider = st.session_state.google_provider
    candidates = provider.get_candidates(company)
    remaining = provider.remaining_requests
    provider_label = f"Google Places API (New) (Live with Fixture Fallback — Requests Remaining: {remaining})"
else:
    provider = FixtureRestaurantProvider()
    candidates = provider.get_candidates(company)
    provider_label = "Deterministic Local Fixture (20 Synthetic Durham Restaurants)"

# Filter candidates
constraint_filter = ConstraintFilter()
passed_candidates, excluded_candidates = constraint_filter.filter_candidates(candidates, company)

# Generate Weekly Schedule
weekly_schedule = None
schedule_error_message = None
try:
    weekly_schedule = scheduler.generate_weekly_schedule(
        company=company,
        candidates=candidates,
        start_date="2026-10-05",
    )
except NoFeasibleCandidatesError as nfe:
    schedule_error_message = str(nfe)

# ==========================================
# TAB 1: Weekly Rotation & Admin Overrides
# ==========================================
with tab_schedule:
    st.markdown("### 🗓️ Proposed 5-Day Meal Rotation")

    if weekly_schedule is None:
        st.error("⚠️ No Feasible Schedule Under Current Constraints")
        st.warning(
            f"All {len(candidates)} candidate restaurants failed company operational filters (delivery distance, budget max, or minimum rating threshold).\n\n"
            "**Actionable Next Steps**:\n"
            "- Expand maximum delivery radius in the sidebar.\n"
            "- Increase budget max per meal.\n"
            "- Lower minimum rating or rating count thresholds."
        )
        if schedule_error_message:
            st.caption(f"Details: {schedule_error_message}")
    else:
        st.caption(
            f"Active provider: **{provider_label}** | Office: Sample Workplace, Durham, NC "
            f"({company.office_lat:.4f}, {company.office_lng:.4f}) | "
            f"Weekly Diversity: **{weekly_schedule.diversity_score * 100:.0f}%** | "
            f"Avg Ranking Score: **{weekly_schedule.average_score:.2f}**"
        )

        for day in weekly_schedule.days:
            with st.container():
                st.markdown(f"#### 📌 {day.day_of_week} ({day.date})")
                col_rec, col_action = st.columns([3, 2])

                with col_rec:
                    rec = day.recommended
                    c = rec.candidate
                    card_html = build_recommendation_card_html(
                        candidate=c,
                        explanation=rec.explanation,
                        score=rec.score,
                    )
                    st.markdown(card_html, unsafe_allow_html=True)

                    # Show alternatives honestly based on actual count
                    n_alts = len(day.alternatives)
                    alt_label = f"View {n_alts} Viable Alternative{'s' if n_alts != 1 else ''} for {day.day_of_week}" if n_alts > 0 else f"No Additional Alternatives for {day.day_of_week}"
                    with st.expander(alt_label):
                        if n_alts == 0:
                            st.info("No further eligible candidates available under current operational constraints.")
                        for alt in day.alternatives:
                            ac = alt.candidate
                            alt_card_html = build_alternative_card_html(
                                alt_rank=alt.rank,
                                candidate=ac,
                                score=alt.score,
                                explanation=alt.explanation,
                            )
                            st.markdown(alt_card_html, unsafe_allow_html=True)

                with col_action:
                    st.markdown("**Admin Decision (Human-in-the-Loop)**")
                    action_options = ["Accept Recommendation"]
                    if day.alternatives:
                        action_options.append("Replace with Alternative")
                    action_options.append("Reject Recommendation")

                    decision_choice = st.selectbox(
                        "Action",
                        options=action_options,
                        key=f"dec_{day.date}",
                    )

                    with st.form(key=f"form_action_{day.date}"):
                        alt_options = [f"#{alt.rank}: {alt.candidate.name} ({alt.candidate.cuisine})" for alt in day.alternatives]
                        selected_alt = None
                        if decision_choice == "Replace with Alternative" and alt_options:
                            selected_alt = st.selectbox("Select Replacement", options=alt_options, key=f"alt_sel_{day.date}")

                        reason_code = None
                        if decision_choice != "Accept Recommendation":
                            reason_code = st.selectbox(
                                "Reason Code",
                                options=[
                                    "cuisine mismatch",
                                    "too expensive",
                                    "too far",
                                    "repetitive",
                                    "dietary mismatch",
                                    "operational concern",
                                    "employee request",
                                    "other",
                                    "auto (classify from note)",
                                ],
                                key=f"rc_{day.date}",
                            )

                        note = st.text_input(
                            "Operational Note (Optional)",
                            placeholder="e.g. Requested by team",
                            max_chars=200,
                            key=f"note_{day.date}",
                        )
                        submitted = st.form_submit_button("Record Decision & Log Feedback", use_container_width=True)

                        if submitted:
                            if decision_choice != "Accept Recommendation" and (
                                reason_code == "auto (classify from note)"
                                or (reason_code == "other" and note.strip())
                            ):
                                reason_code = st.session_state.classifier.classify_override_reason(note)

                            if decision_choice == "Accept Recommendation":
                                dec_enum = AdminDecision.ACCEPTED
                                rep_id = None
                                effective_place = rec.candidate
                            elif decision_choice == "Replace with Alternative" and selected_alt:
                                dec_enum = AdminDecision.REPLACED
                                rank_num = int(selected_alt.split(":")[0].replace("#", ""))
                                rep_c = next(a for a in day.alternatives if a.rank == rank_num)
                                rep_id = rep_c.candidate.place_id
                                effective_place = rep_c.candidate
                            else:
                                dec_enum = AdminDecision.REJECTED
                                rep_id = None
                                effective_place = None

                            # Save Admin Record (idempotent upsert on company_id, date)
                            admin_record = AdminFeedbackRecord(
                                feedback_id=f"fb_{day.date}_{company.company_id}",
                                company_id=company.company_id,
                                date=day.date,
                                scheduled_place_id=rec.candidate.place_id,
                                decision=dec_enum,
                                replacement_place_id=rep_id,
                                reason_code=reason_code,
                                notes=note,
                                created_at=datetime.now().isoformat(),
                            )
                            st.session_state.repo.save_admin_feedback(admin_record)

                            # Feedback Semantics:
                            # - Accept / Replace: Meal is served. Generate or update synthetic employee feedback.
                            # - Reject: Meal is canceled. No meal was served, so delete any previous employee feedback and generate none.
                            if dec_enum == AdminDecision.REJECTED:
                                st.session_state.repo.delete_employee_feedback(company.company_id, day.date)
                                st.warning(f"Recorded decision 'Reject Recommendation' for {day.day_of_week}. Recommendation rejected; meal canceled and no employee feedback generated.")
                            else:
                                emp_signal = st.session_state.synth_gen.generate_employee_signal(
                                    candidate=effective_place,
                                    company=company,
                                    date=day.date,
                                )
                                st.session_state.repo.save_employee_feedback(emp_signal)
                                st.success(f"Recorded decision '{decision_choice}' for {day.day_of_week}! Synthetic employee signal generated for served meal.")

                            st.rerun()

                st.markdown("---")

# ==========================================
# TAB 2: Restaurant Pool & Constraints
# ==========================================
with tab_candidates:
    st.markdown("### 🏪 Candidate Generation and Hard Operational Constraints")
    st.markdown(
        """
        The marketplace scheduling problem begins upstream of employee ordering.
        Hard operational constraints filter out infeasible restaurants before scoring.
        Violations are never masked inside soft ranking scores.
        """
    )
    st.info(
        "ℹ️ **Fully Synthetic Fixture Realism & Truthful Semantics**:\n"
        "- **Synthetic Identity & Geography**: The default fixture models realistic Durham area restaurants using fictional names, plausible local coordinates, categories, ratings, and review counts.\n"
        "- **Synthetic Operational Attributes**: Order minimums, cutoff windows, prep times, historical acceptance, and delivery eligibility are synthetic assumptions for this portfolio experiment.\n"
        "- **Delivery Availability**: Google Places API only provides `business_status=OPERATIONAL` (physical venue open). "
        "It does NOT verify workplace catering or corporate delivery availability. Delivery status is modeled as `unverified` and permitted under an explicit prototype assumption.\n"
        "- **Synthetic Failure Candidates**: Candidates designed to test boundary failure conditions (distance, low rating, high price, unavailable) use explicit synthetic identities to test system edge cases."
    )

    col_stat1, col_stat2, col_stat3 = st.columns(3)
    col_stat1.metric("Total Candidates Retrieved", len(candidates))
    col_stat2.metric("Eligible Candidates (Passed)", len(passed_candidates))
    col_stat3.metric("Excluded Candidates (Hard Violations)", len(excluded_candidates))

    # Passed Candidates Table
    st.markdown("#### ✅ Eligible Restaurants for Ranking")
    passed_rows = [
        {
            "Place ID": c.place_id,
            "Name": c.name,
            "Cuisine": c.cuisine,
            "Rating": (
                f"{c.rating:.1f}★ ({c.user_ratings_count} synthetic reviews)"
                if c.source == "fixture"
                else (
                    f"{c.rating:.1f}★ ({c.user_ratings_count} public reviews)"
                    if c.rating is not None and c.user_ratings_count is not None
                    else (f"{c.rating:.1f}★" if c.rating is not None else "Unavailable")
                )
            ),
            "Price Level": f"Level {c.price_level}" if c.price_level is not None else "Unavailable",
            "Distance (km)": f"{c.distance_km:.1f} km",
            "Dietary Tags": ", ".join(c.dietary_tags) if c.dietary_tags else "None",
            "Venue Status": c.venue_operational_status,
            "Delivery Status": "delivery: synthetic eligible" if c.source == "fixture" else c.delivery_status,
            "Source": c.source,
            "Min Order ($) (Informational)": f"${c.order_minimum_usd:.0f}",
            "Cutoff (h) (Informational)": f"{c.cutoff_hours_before:.1f}h",
        }
        for c in passed_candidates
    ]
    render_table(passed_rows)

    # Excluded Candidates Table
    if excluded_candidates:
        st.markdown("#### ❌ Excluded Candidates and Failure Explanations")
        st.caption("Each candidate below was excluded strictly by company-level operational rules:")
        excluded_rows = [
            {
                "Name": res.candidate.name,
                "Cuisine": res.candidate.cuisine,
                "Distance": f"{res.candidate.distance_km:.1f} km",
                "Rating": (
                    f"{res.candidate.rating:.1f}★"
                    if res.candidate.rating is not None
                    else "Unavailable"
                ),
                "Price Level": (
                    f"Level {res.candidate.price_level}"
                    if res.candidate.price_level is not None
                    else "Unavailable"
                ),
                "Venue Status": res.candidate.venue_operational_status,
                "Delivery Status": (
                    (
                        "delivery: synthetic eligible"
                        if (res.candidate.is_open_for_delivery and res.candidate.delivery_status != "synthetic_unavailable")
                        else "delivery: synthetic unavailable"
                    )
                    if res.candidate.source == "fixture"
                    else res.candidate.delivery_status
                ),
                "Violations": " | ".join(res.rejection_reasons),
            }
            for res in excluded_candidates
        ]
        render_table(excluded_rows)

# ==========================================
# TAB 3: Feedback & Performance Metrics
# ==========================================
with tab_metrics:
    st.markdown("### 📊 Operational & Evaluation Dashboard")
    st.caption(
        "Strictly separating **Observed Historical Feedback Metrics** (recorded Admin decisions and employee review signals) "
        "from **Proposed Schedule Plan Metrics** (attributes of the current 5-day proposed rotation)."
    )

    avg_rec_score = weekly_schedule.average_score if weekly_schedule else 0.0
    metrics = st.session_state.calc.compute_metrics(
        company_id=company.company_id,
        average_recommendation_score=avg_rec_score,
    )

    # 1. Historical Feedback & Human Adoption
    st.markdown("#### 📜 Historical Human Adoption & Feedback Metrics (Logged History)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Admin Acceptance Rate",
        f"{metrics.admin_acceptance_rate * 100:.1f}%" if metrics.admin_acceptance_rate is not None else "N/A",
        help="Proportion of logged decisions accepted without modification. N/A when no decisions logged.",
    )
    m2.metric(
        "Admin Override Rate",
        f"{metrics.admin_override_rate * 100:.1f}%" if metrics.admin_override_rate is not None else "N/A",
        help="Proportion of logged decisions replaced or rejected. N/A when no decisions logged.",
    )
    m3.metric(
        "Avg Employee Review",
        f"{metrics.average_employee_review_score:.2f}★" if metrics.average_employee_review_score is not None else "N/A",
        help="Average rating from synthetic employee feedback for meals actually served. N/A when no meals served.",
    )
    m4.metric(
        "Meals Served",
        f"{metrics.total_meals_served}",
        help="Total meals accepted or replaced and delivered to employees.",
    )
    m5.metric(
        "Decisions Logged",
        f"{metrics.total_scheduled_meals}",
        help="Total Admin decisions recorded (Accepted + Replaced + Rejected).",
    )

    st.markdown("---")

    # 2. Current Proposed Schedule Plan Metrics
    st.markdown("#### 🗓️ Current Proposed Schedule Plan Metrics (Weekly Plan)")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric(
        "Proposed Diversity Score",
        f"{weekly_schedule.diversity_score * 100:.0f}%" if weekly_schedule else "N/A",
        help="Ratio of distinct cuisines in the proposed 5-day rotation.",
    )
    p2.metric(
        "Proposed Repetition Rate",
        f"{weekly_schedule.repetition_rate * 100:.1f}%" if weekly_schedule else "N/A",
        help="Proportion of repeated cuisines in the current proposed 5-day rotation.",
    )
    p3.metric(
        "Avg Baseline Score",
        f"{weekly_schedule.average_score:.2f}" if weekly_schedule else "N/A",
        help="Mean normalized ranking score of recommendations in the proposed schedule.",
    )
    p4.metric(
        "Pre-filtered Ineligible Candidates",
        f"{len(excluded_candidates)}",
        help="Total candidate restaurants excluded upstream by hard constraints (distance, budget, rating) before ranking; 0 enter the proposed schedule.",
    )

    st.markdown("---")
    col_hist1, col_hist2 = st.columns(2)

    with col_hist1:
        st.markdown("#### 📝 Recorded Admin Decisions (SQLite)")
        admin_history = st.session_state.repo.get_admin_feedback(company.company_id)
        if admin_history:
            admin_data = [
                {
                    "Date": r.date,
                    "Decision": r.decision.value.upper(),
                    "Scheduled": r.scheduled_place_id,
                    "Replacement": r.replacement_place_id or "-",
                    "Reason": r.reason_code or "-",
                    "Notes": r.notes or "-",
                }
                for r in reversed(admin_history)
            ]
            render_table(admin_data)
        else:
            st.info("No Admin decisions logged yet. Use the 'Weekly Rotation & Overrides' tab to accept, replace, or reject recommendations.")

    with col_hist2:
        st.markdown("#### 👥 Observed Synthetic Employee Signals (SQLite)")
        emp_history = st.session_state.repo.get_employee_feedback(company.company_id)
        if emp_history:
            emp_data = [
                {
                    "Date": s.date,
                    "Place ID": s.place_id,
                    "Participation": f"{s.participation_rate * 100:.0f}%",
                    "Avg Rating": f"{s.average_rating:.2f}★",
                    "Dietary Sat.": f"{s.dietary_satisfaction * 100:.0f}%",
                    "Repeat Req": "Yes" if s.repeat_request else "No",
                }
                for s in reversed(emp_history)
            ]
            render_table(emp_data)
        else:
            st.info("No employee signals generated yet. Signals are generated only when meals are actually served (Accepted or Replaced). Rejections generate zero employee feedback.")

    if st.button("🗑️ Reset All Feedback History", help="Clears SQLite records to restart evaluation"):
        st.session_state.repo.clear_all()
        st.success("Cleared all feedback records!")
        st.rerun()

# ==========================================
# TAB 4: ML Acceptance Experiment
# ==========================================
with tab_ml:
    st.markdown("### 🧪 Machine Learning Acceptance Experiment")
    st.markdown(
        """
        **Product Hypothesis**: Can a machine learning classifier predict whether an Admin will accept a recommended
        restaurant or request an override, outperforming a simple linear score threshold?

        *Methodology & Rigor*:
        - **Outcome Variable**: Probabilistic binary outcome generated via a logistic latent utility function and Bernoulli trial ($P < \\sigma(\\text{logit})$).
        - **Feature Alignment**: Uses the exact 8 positive features scored by `RankingEngine` (including `diversity_bonus`).
        - **Dataset Size**: 500 synthetic historical interaction events (fixed seed = 42).
        - **Stratified Partitioning**: 80% Train (400), 20% Test (100) with preserved positive/negative proportions across both splits.
        - **Standardization**: Train-only z-score scaling is applied inside `SimpleLogisticRegression` before L2 regularization (`λ = 0.05`).
        - **ROC-AUC Metric**: Computed using tied-rank Mann-Whitney U statistics alongside Specificity (TNR) and raw confusion counts.
        """
    )

    if st.button("🚀 Run Reproducible ML Experiment", type="primary"):
        exp = AcceptanceExperiment(seed=42, n_samples=500)
        res = exp.run_experiment()

        st.markdown("#### 📊 Dataset Class Distributions")
        dist_rows = []
        for split_name, dist in res.class_distributions.items():
            dist_rows.append(
                {
                    "Split": split_name.capitalize(),
                    "Total Samples": dist["total"],
                    "Accepted (1)": dist["positive"],
                    "Overridden (0)": dist["negative"],
                    "Acceptance Rate": f"{dist['positive_pct']:.1f}%",
                }
            )
        render_table(dist_rows)

        st.markdown(f"#### 📈 Comparative Evaluation Results (Test Set, N={res.test_size})")
        eval_rows = []
        for model_name, m_vals in res.metrics.items():
            eval_rows.append(
                {
                    "Model": model_name,
                    "Accuracy": f"{m_vals['accuracy'] * 100:.2f}%",
                    "Precision": f"{m_vals['precision'] * 100:.2f}%",
                    "Recall": f"{m_vals['recall'] * 100:.2f}%",
                    "Specificity (TNR)": f"{m_vals['specificity'] * 100:.2f}%",
                    "F1 Score": f"{m_vals['f1']:.4f}",
                    "ROC-AUC": f"{m_vals['roc_auc']:.4f}",
                    "TP / FP / TN / FN": f"{m_vals['tp']} / {m_vals['fp']} / {m_vals['tn']} / {m_vals['fn']}",
                }
            )
        render_table(eval_rows)

        st.markdown("#### ⚖️ Scientific Conclusion: ML Evidence Remains Inconclusive")
        maj_m = res.metrics["Majority-Class Baseline (Always Accept)"]
        base_m = res.metrics["Baseline (Deterministic Threshold)"]
        lr_m = res.metrics["Logistic Regression"]
        dt_m = res.metrics["Decision Tree"]
        st.info(
            "**Methodological Finding**: Even after aligning features and standardizing Logistic Regression, this synthetic benchmark does **not** prove production ML superiority over the deterministic baseline.\n\n"
            f"- **Majority-Class Floor**: Always predicting `Accept` already achieves **{maj_m['accuracy'] * 100:.2f}% accuracy** and **{maj_m['f1']:.4f} F1** at **{maj_m['specificity'] * 100:.2f}% specificity** (`{maj_m['tp']}/{maj_m['fp']}/{maj_m['tn']}/{maj_m['fn']}`).\n"
            f"- **Deterministic Baseline Threshold**: Achieves the highest **precision ({base_m['precision'] * 100:.2f}%)** and **specificity ({base_m['specificity'] * 100:.2f}%)**, reducing weak suggestions sent to Admins (`ROC-AUC: {base_m['roc_auc']:.4f}`).\n"
            f"- **Standardized Logistic Regression**: Reaches **{lr_m['recall'] * 100:.2f}% recall**, **{lr_m['f1']:.4f} F1**, and **{lr_m['roc_auc']:.4f} ROC-AUC** because synthetic labels come from a linear logit model, yet specificity drops to **{lr_m['specificity'] * 100:.2f}%** (`FP={lr_m['fp']}` weak suggestions accepted).\n"
            f"- **Decision Tree (Depth 4)**: Scores **{dt_m['accuracy'] * 100:.2f}% accuracy** and **{dt_m['f1']:.4f} F1**, but drops to **{dt_m['roc_auc']:.4f} ROC-AUC** on `N={res.test_size}`.\n\n"
            "This experiment demonstrates evaluation rigor, base-rate floors, and guardrail trade-offs—not proof that ML should replace an explainable linear ranker without real interaction data."
        )

        st.markdown("#### 🔍 Standardized Logistic Regression Feature Importance (Normalized |Coefficients|)")
        feat_rows = [
            {"Feature": feat, "Relative Importance": f"{val * 100:.1f}%"}
            for feat, val in sorted(res.feature_importances.items(), key=lambda x: x[1], reverse=True)
        ]
        render_table(feat_rows)

        st.markdown("#### ⚠️ Rigorous Limitations & Scientific Boundary")
        for lim in res.limitations:
            st.markdown(f"- ⚠️ **{lim}**")

# ==========================================
# TAB 5: Evidence & Assumptions
# ==========================================
with tab_about:
    st.markdown("### 📖 Evidence & Methodology Boundary")
    st.markdown(
        f"""
        #### Context and Purpose
        This project is a technical portfolio and learning laboratory in **Applied AI / ML Product Management**.
        It explores the upstream problem of workplace meal scheduling: deciding which restaurants appear in a 
        company's recurring rotation before employees choose individual meals.

        #### Confirmed Facts vs. Prototype Hypotheses
        Following `docs/EVIDENCE_AND_ASSUMPTIONS.md`:
        - **Public Facts**: When optional external APIs are enabled, observed business listings provide public venue
          metadata (identity, location coordinates, public ratings, review counts, and venue operational status).
        - **Portfolio Hypotheses**: The linear scoring formulation, specific feature weights, synthetic employee
          signals, and acceptance prediction models are prototype hypotheses for study.
        - **Zero Secret Execution**: The system operates completely in fixture mode without external credentials.
        - **Security & Privacy**: No proprietary datasets, commercial enterprise data, or confidential secrets are used or claimed.

        #### Geographic Anchor & Portfolio Boundary
        The demo uses central Durham, NC (`{company.office_lat:.4f}, {company.office_lng:.4f}`) loaded from `data/fixtures/company_profile.json` as a neutral geographic anchor for office meal delivery.
        The project is an independent portfolio and learning artifact and is not an internal product or endorsed solution
        of any commercial entity.

        #### Fully Synthetic Fixture Boundary
        The default fixture uses fictional restaurant identities, plausible Durham coordinates, synthetic ratings,
        and modeled operational attributes. This ensures no real-world business is misrepresented by simulated ratings,
        delivery attributes, or operational constraints. Boundary failure test cases use clearly labeled synthetic candidates.

        #### Adapter & Integration Status Audit
        - **TypeSafe / JEV Classifier Adapter**: Wired into Google Places cuisine normalization and Admin override-reason auto-classification, running strictly in deterministic rule-based fallback mode (`is_live={st.session_state.classifier.is_live}`). Live external API calls are not implemented.
        - **Google Places API (New)**: When enabled, sends `POST` requests to `places.googleapis.com/v1/places:searchNearby` with `X-Goog-Api-Key` and `X-Goog-FieldMask` headers. `businessStatus=OPERATIONAL` verifies physical venue operation, not corporate catering delivery availability. Delivery availability is modeled as unverified.
        - **Session-Isolated Persistence**: By default, each Streamlit session stores Admin decisions and synthetic employee signals in an isolated temporary SQLite database (override with `MEAL_SCHEDULER_DB_PATH` for local persistence across restarts). Future ranking adaptation or weight retraining from persisted feedback is a production roadmap capability; the current ranker does not retrain or update weights from persisted Admin decisions.
        - **Repetition Window**: The scheduler currently enforces within-week place avoidance, non-consecutive cuisine rules,
          and repetition penalties. During a scheduling run, previously used candidates may re-enter the candidate pool when fewer than four unused eligible candidates remain (reintroduced candidates retain the repetition penalty); true multi-week 14-day date-aware repetition tracking is not yet implemented.
        - **Missing Price Metadata**: When public place data omits price levels (or returns `PRICE_LEVEL_UNSPECIFIED`), the candidate preserves `price_level=None` and budget constraints are not applied (budget eligibility is unverified). Ranking applies an internal neutral prototype estimate of US$18 for `price_fit`; this is an internal ranking estimate only, not an observed price from Google Places.
        """
    )
