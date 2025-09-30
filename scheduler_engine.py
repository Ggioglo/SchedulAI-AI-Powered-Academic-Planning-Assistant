import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime, timedelta
from collections import defaultdict

# Semantic search import
from semantic_search_engine import get_courses_for_job_semantic

# Load datasets
workingdata_df = pd.read_excel("NOVA_former_students.xlsx")
courses_df = pd.read_excel("NOVA_BA_Program_2024_25_Courses.xlsx")

# Clean column names
courses_df.columns = courses_df.columns.str.strip()

# Process schedules
schedule_entries = []
for section in ["A", "B", "C"]:
    col = f"Schedule {section}"
    if col in courses_df.columns:
        temp_df = courses_df.copy()
        temp_df["Schedule"] = temp_df[col]
        temp_df["Section"] = section
        temp_df = temp_df.drop(columns=[c for c in ["Schedule A", "Schedule B", "Schedule C"] if c in temp_df.columns])
        temp_df = temp_df.dropna(subset=["Schedule"])
        schedule_entries.append(temp_df)

df_sections = pd.concat(schedule_entries, ignore_index=True)

def parse_and_compute_times(schedule_str):
    if pd.isna(schedule_str): return [np.nan]*6
    result = []
    try:
        for part in schedule_str.split(", "):
            if "(" in part and "-" in part:
                base, duration = part.rsplit(" (", 1)
                duration = duration.replace("h", "").replace(")", "").strip()
                hours = float(duration)
                day, time_range = base.strip().split(" ", 1)
                start_time = time_range.split(" - ")[0].strip()
                start_dt = datetime.strptime(start_time, "%H:%M")
                end_dt = start_dt + timedelta(hours=hours)
                result.extend([day, start_dt.strftime("%H:%M"), end_dt.strftime("%H:%M")])
    except:
        result = [np.nan]*6
    while len(result) < 6: result.extend([np.nan]*3)
    return result[:6]

schedule_df = df_sections["Schedule"].apply(parse_and_compute_times)
schedule_df = pd.DataFrame(schedule_df.tolist(), columns=[
    "Weekday 1", "Start Time 1", "End Time 1",
    "Weekday 2", "Start Time 2", "End Time 2"])

courses_df.drop(columns=["Sections"], inplace=True, errors='ignore')
df_courses_cleaned = pd.concat([df_sections.drop(columns=["Schedule"]), schedule_df], axis=1)

# TF-IDF Recommendation using workingdata.xlsx
tfidf_data = workingdata_df.dropna(subset=["Schedule", "Career Goal"])
tfidf_data["Courses Clean"] = tfidf_data["Schedule"].str.lower()
tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w[\w&\-]+\b")
tfidf_matrix = tfidf.fit_transform(tfidf_data["Courses Clean"])

job_titles = tfidf_data["Career Goal"].unique()
job_title_vectors = {
    job: np.asarray(tfidf_matrix[tfidf_data["Career Goal"].to_numpy() == job].mean(axis=0))
    for job in job_titles
}

def recommend_courses_for_job(job_title, top_n=10, use_semantic=False):
    if use_semantic:
        try:
            results = get_courses_for_job_semantic(job_title, top_k=top_n)
            if "Name" in results.columns:
                matched_df = df_courses_cleaned[df_courses_cleaned["Course Name"].isin(results["Name"])]
                return matched_df
        except Exception as e:
            print(f"[Semantic Search Error] {e} - Falling back to TF-IDF")

    # Default: TF-IDF
    if job_title not in job_title_vectors:
        return df_courses_cleaned.sample(n=top_n, random_state=42)
    job_vec = job_title_vectors[job_title]
    course_names = df_courses_cleaned["Course Name"].str.lower().tolist()
    course_vecs = tfidf.transform(course_names)
    sims = cosine_similarity(job_vec, course_vecs).flatten()
    top_indices = sims.argsort()[::-1]
    sorted_courses = df_courses_cleaned.iloc[top_indices].copy()
    return sorted_courses.head(top_n)

def has_conflict(row, occupied):
    for i in [1, 2]:
        day = row.get(f"Weekday {i}")
        start = row.get(f"Start Time {i}")
        end = row.get(f"End Time {i}")
        if pd.isna(day) or pd.isna(start) or pd.isna(end): continue
        start_dt = datetime.strptime(start, "%H:%M")
        end_dt = datetime.strptime(end, "%H:%M")
        for occ_day, occ_start, occ_end in occupied:
            if day == occ_day and not (end_dt <= occ_start or start_dt >= occ_end):
                return True
    return False

def assign_courses_to_terms(courses, return_unassigned=False):
    semester_ects = defaultdict(int)
    term_ects = defaultdict(int)
    term_schedule = defaultdict(list)
    term_occupied = defaultdict(list)
    assigned_course_codes = set()
    out_program_ects_total = 0
    max_out_program_ects = 7
    unassigned_courses = []

    for _, course in courses.iterrows():
        course_code = course["Course Code"]
        ects = course["ECTS"]
        is_out_program = str(course["Business Analytics"]).strip().lower() == "out of program"
        assigned = False

        if course_code in assigned_course_codes: continue
        if is_out_program and (out_program_ects_total + ects > max_out_program_ects): continue

        term_preferences = ["T1", "T2", "T3", "T4"]
        term_preferences.sort(key=lambda t: term_ects[t])

        for term in term_preferences:
            semester = "S1" if term in ["T1", "T2"] else "S2"
            if course.get(term) == "x":
                if has_conflict(course, term_occupied[term]): continue
                if semester_ects[semester] + ects > 28: continue

                term_schedule[term].append(course.to_dict())
                semester_ects[semester] += ects
                term_ects[term] += ects
                if is_out_program: out_program_ects_total += ects
                for i in [1, 2]:
                    day = course.get(f"Weekday {i}")
                    start = course.get(f"Start Time {i}")
                    end = course.get(f"End Time {i}")
                    if pd.notna(day) and pd.notna(start) and pd.notna(end):
                        start_dt = datetime.strptime(start, "%H:%M")
                        end_dt = datetime.strptime(end, "%H:%M")
                        term_occupied[term].append((day, start_dt, end_dt))
                assigned_course_codes.add(course_code)
                assigned = True
                break

        if not assigned:
            unassigned_courses.append(course)

    if return_unassigned:
        return term_schedule, pd.DataFrame(unassigned_courses)
    return term_schedule
