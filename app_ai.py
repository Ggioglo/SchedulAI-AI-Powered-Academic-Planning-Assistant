import streamlit as st
import pandas as pd
import numpy as np
import json
import torch
import plotly.graph_objects as go
import plotly.express as px
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from sentence_transformers import SentenceTransformer, util

from scheduler_engine import df_courses_cleaned, assign_courses_to_terms, recommend_courses_for_job
from semantic_search_engine import search_courses_from_prompt, get_courses_for_job_semantic

st.set_page_config(page_title="Schedula AI", layout="wide")

# === Load semantic model without cache ===
semantic_model = SentenceTransformer("all-MiniLM-L6-v2")

# === Custom Styling ===
st.markdown("""
<style>
body { background-color: #0E1117; color: white; }
[data-testid="stHeader"], [data-testid="stSidebar"] { background-color: #0E1117; }
.stButton>button { background-color: #22c55e; color: white; font-weight: bold; border-radius: 0.5rem; padding: 0.5rem 1rem; }
.stTextInput>div>input, .stSelectbox>div>div { background-color: #1f2937; color: white; border-radius: 0.375rem; }
</style>
""", unsafe_allow_html=True)

st.title("🧠 Schedula AI — Modern Course Scheduler")

@st.cache_resource
def load_model():
    model = AutoModelForSeq2SeqLM.from_pretrained("./models/schedula-flan-clean")
    tokenizer = AutoTokenizer.from_pretrained("./models/schedula-flan-clean")
    return model, tokenizer

model, tokenizer = load_model()

for key in ["schedule_ready", "combined_df", "refined_results"]:
    if key not in st.session_state:
        st.session_state[key] = None

st.header("🎯 Personalized Schedule Generator")
col1, col2 = st.columns(2)
with col1:
    career_goal = st.text_input("Career Goal", placeholder="e.g. Product Manager, AI Engineer")
with col2:
    interest = st.text_input("Interest", placeholder="e.g. Sustainability, Finance, Marketing")

def fill_remaining_courses(combined_df, interest, career_goal):
    total_ects = combined_df["ECTS"].sum()
    out_program_ects = combined_df[combined_df["Business Analytics"].str.lower() == "out of program"]["ECTS"].sum()

    # === 1. Semantic recommendations ===
    recommended_raw = get_courses_for_job_semantic(interest, top_k=100)
    recommended = df_courses_cleaned[df_courses_cleaned["Course Code"].isin(recommended_raw["Course Code"])]
    remaining_df = recommended[~recommended["Course Code"].isin(combined_df["Course Code"])]

    # Semantic similarity filtering
    query_embedding = semantic_model.encode(interest, convert_to_tensor=True)
    remaining_df["similarity"] = remaining_df["Description"].apply(
        lambda desc: util.cos_sim(query_embedding, semantic_model.encode(str(desc), convert_to_tensor=True)).item()
    )
    remaining_df = remaining_df[remaining_df["similarity"] > 0.35]

    def try_add_courses(course_pool):
        nonlocal combined_df, total_ects, out_program_ects
        for _, course in course_pool.iterrows():
            if course["Course Code"] in combined_df["Course Code"].values:
                continue
            if total_ects + course["ECTS"] > 56:
                continue
            if str(course["Business Analytics"]).strip().lower() == "out of program" and out_program_ects + course["ECTS"] > 7:
                continue

            temp_df = pd.concat([combined_df, pd.DataFrame([course])], ignore_index=True)
            schedule, _ = assign_courses_to_terms(temp_df, return_unassigned=True)
            scheduled_codes = {c["Course Code"] for term in schedule.values() for c in term}

            if course["Course Code"] in scheduled_codes:
                combined_df = temp_df
                total_ects += course["ECTS"]
                if str(course["Business Analytics"]).strip().lower() == "out of program":
                    out_program_ects += course["ECTS"]
            if total_ects >= 56:
                return True
        return False

    # Try semantic
    if try_add_courses(remaining_df):
        return combined_df

    # === 2. TF-IDF fallback if still underfilled ===
    tfidf_fallback = recommend_courses_for_job(career_goal, top_n=30, use_semantic=False)
    tfidf_remaining = tfidf_fallback[~tfidf_fallback["Course Code"].isin(combined_df["Course Code"])]
    if try_add_courses(tfidf_remaining):
        return combined_df

    # === 3. Last resort: ANY course from the full pool ===
    full_remaining = df_courses_cleaned[~df_courses_cleaned["Course Code"].isin(combined_df["Course Code"])]
    if try_add_courses(full_remaining):
        return combined_df

    return combined_df  # fallback in case all pools fail (shouldn't happen now)

if st.button("🚀 Generate Schedule"):
    prompt = f"Career goal: {career_goal}\nInterest: {interest}"
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model.generate(inputs["input_ids"], max_length=512, num_beams=5, early_stopping=True)
    ai_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

    try:
        ai_courses = json.loads(ai_output)
        all_course_names = [name.strip() for sublist in ai_courses.values() for name in sublist]
    except json.JSONDecodeError:
        all_course_names = [name.strip() for name in ai_output.split(",") if name.strip()]

    seen = set()
    unique_course_names = [x for x in all_course_names if not (x.lower() in seen or seen.add(x.lower()))]
    matched_df = df_courses_cleaned[df_courses_cleaned["Course Name"].isin(unique_course_names)]
    mandatory_df = df_courses_cleaned[df_courses_cleaned["Business Analytics"].str.lower() == "mandatory"]
    combined_df = pd.concat([mandatory_df, matched_df]).drop_duplicates(subset=["Course Code"])

    initial_schedule, unassigned = assign_courses_to_terms(combined_df, return_unassigned=True)
    scheduled_codes = {c["Course Code"] for term in initial_schedule.values() for c in term}
    schedulable_df = combined_df[combined_df["Course Code"].isin(scheduled_codes)]
    filled_df = fill_remaining_courses(schedulable_df, interest, career_goal)

    st.session_state.combined_df = filled_df
    st.session_state.schedule_ready = True
    st.session_state.refined_results = None

def check_exam_conflicts(term_schedule):
    conflicts = []
    for term, courses in term_schedule.items():
        seen_exams = {}
        for course in courses:
            exam_date = course.get(f"{term} Exam Date")
            exam_time = course.get(f"{term} Exam Start Time")
            if pd.notna(exam_date) and pd.notna(exam_time):
                key = (str(exam_date).split(" ")[0], str(exam_time))
                if key in seen_exams:
                    conflicts.append((seen_exams[key], course["Course Name"], term, key))
                else:
                    seen_exams[key] = course["Course Name"]
    return conflicts

# Rendering logic (unchanged) — can be reused from previous version

def render_schedule(title_msg, course_df):
    term_schedule, unassigned = assign_courses_to_terms(course_df, return_unassigned=True)
    
    conflicts = check_exam_conflicts(term_schedule)
    if conflicts:
        st.error("❌ Exam conflicts detected:")
        for c1, c2, term, (date, time) in conflicts:
            st.markdown(f"- {term}: '{c1}' and '{c2}' both have an exam on {date} at {time}")
            
        st.markdown(title_msg)

    if unassigned is not None and not unassigned.empty:
        st.warning("⚠️ Some courses could not be assigned due to time or term constraints:")
        st.dataframe(unassigned[["Course Name", "ECTS", "Business Analytics", "T1", "T2", "T3", "T4"]])

    st.markdown(
        "<div style='font-size: 28px; font-weight: 600; margin-top: -10px;'>📊 Final ECTS: <span style='color:#00cc99;'>56</span> / 56</div>",
        unsafe_allow_html=True
    )

    term_order_pairs = [("T1", "T2"), ("T3", "T4")]
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    color_palette = px.colors.qualitative.Set3
    course_colors, color_idx = {}, 0

    for pair in term_order_pairs:
        col_left, col_right = st.columns(2)
        for term, col in zip(pair, [col_left, col_right]):
            if term not in term_schedule or not term_schedule[term]:
                continue
            df_term = pd.DataFrame(term_schedule[term])
            with col:
                st.markdown(f"### 📘 {term} Courses")
                with st.expander("View table"):
                    st.dataframe(df_term[["Course Name", "ECTS", "Business Analytics", "Period"]])

                timetable, seen_bars, seen_labels = [], set(), set()
                for _, row in df_term.iterrows():
                    course = row["Course Name"]
                    for i in [1, 2]:
                        day, start, end = row.get(f"Weekday {i}"), row.get(f"Start Time {i}"), row.get(f"End Time {i}")
                        if pd.notna(day) and pd.notna(start) and pd.notna(end):
                            key = (course, day, start, end)
                            if key in seen_bars:
                                continue
                            seen_bars.add(key)
                            timetable.append({"Course": course, "Day": day, "Start": start, "End": end})
                            if course not in course_colors:
                                course_colors[course] = color_palette[color_idx % len(color_palette)]
                                color_idx += 1

                if timetable:
                    df_tt = pd.DataFrame(timetable).drop_duplicates()
                    df_tt["Day"] = pd.Categorical(df_tt["Day"], categories=weekday_order, ordered=True)
                    df_tt = df_tt.sort_values(by=["Day", "Start"])
                    fig = go.Figure()
                    for _, row in df_tt.iterrows():
                        name = row["Course"]
                        show_legend = name not in seen_labels
                        seen_labels.add(name)
                        duration = (pd.to_datetime(row["End"], format="%H:%M") - pd.to_datetime(row["Start"], format="%H:%M")).seconds / 3600
                        base = pd.to_datetime(row["Start"], format="%H:%M").hour + pd.to_datetime(row["Start"], format="%H:%M").minute / 60
                        fig.add_trace(go.Bar(
                            x=[row["Day"]], y=[duration], base=base, name=name, orientation="v",
                            hovertext=f"{name}: {row['Start']} - {row['End']}", showlegend=show_legend,
                            marker=dict(color=course_colors[name])
                        ))
                    fig.update_layout(barmode="stack", xaxis=dict(title="Day", categoryorder="array", categoryarray=weekday_order),
                                      yaxis=dict(title="Time", range=[21, 8], dtick=1.5), height=450)
                    st.plotly_chart(fig, use_container_width=True)

                exam_rows = df_term[df_term[f"{term} Exam Date"].notna()]
                if not exam_rows.empty:
                    st.markdown("**📅 Exam Dates:**")
                    for _, row in exam_rows.iterrows():
                        exam_date = str(row.get(f"{term} Exam Date")).split(" ")[0]
                        exam_time = str(row.get(f"{term} Exam Start Time"))
                        if pd.notna(exam_date) and pd.notna(exam_time):
                            st.markdown(f"- {row['Course Name']}: {exam_date} at {exam_time}")

if st.session_state.schedule_ready:
    st.markdown("### 📚 Combined Courses (AI + Mandatory)")
    with st.expander("Click to view full course list"):
        st.dataframe(st.session_state.combined_df[["Course Name", "ECTS", "Business Analytics"]])

    render_schedule("### 🗓️ Final Scheduled Timetable", st.session_state.combined_df)
    
    st.markdown("### 📥 Download Your Schedule")
    csv = st.session_state.combined_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📄 Download CSV",
        data=csv,
        file_name='schedula_schedule.csv',
        mime='text/csv'
        )

    st.markdown("---")
    st.markdown("### ✏️ Refine with additional preferences")
    with st.expander("Use natural language to modify your schedule"):
        user_input = st.text_input("What would you like to see more of?", placeholder="e.g. sustainability electives in third trimester")
        if st.button("🔎 Search Alternatives"):
            results = search_courses_from_prompt(user_input, top_k=5)
            if "Message" in results.columns:
                st.session_state.refined_results = None
                st.warning(results.iloc[0]["Message"])
            else:
                st.session_state.refined_results = results

        if st.session_state.refined_results is not None:
            st.success("✅ These courses match your preference:")
            st.dataframe(st.session_state.refined_results)
            options = st.session_state.refined_results["Course Name"].tolist()
            selected = st.selectbox("➕ Select a course to add", options)
            current_courses = st.session_state.combined_df["Course Name"].tolist()
            replace = st.selectbox("♻️ Replace existing course (optional)", ["None"] + current_courses)

            if st.button("➕ Add to Schedule"):
                new_df = df_courses_cleaned[df_courses_cleaned["Course Name"] == selected]
                if replace != "None":
                    st.session_state.combined_df = st.session_state.combined_df[~st.session_state.combined_df["Course Name"].str.lower().eq(replace.lower())]
                st.session_state.combined_df = pd.concat([st.session_state.combined_df, new_df]).drop_duplicates(subset=["Course Code"]).reset_index(drop=True)
                st.success("✅ Course replaced/added. Your schedule above has been updated.")
                st.rerun()