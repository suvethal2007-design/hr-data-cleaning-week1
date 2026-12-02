"""
02_clean_hr_data.py
-------------------
Cleans data/raw_hr_data.csv  ->  output/cleaned_hr_data.csv (+ .xlsx)
Every step appends to a CLEANING LOG so the report can quote exact counts.

Pipeline
  1. Load & profile raw data
  2. Standardise text (trim, case, aliases, typos)
  3. Remove duplicates (exact + near-duplicate after normalisation)
  4. Fix data types (dates, currency strings, numeric text)
  5. Detect & correct invalid values (range / logic / format rules)
  6. Handle missing values (documented imputation strategy per column)
  7. Cross-field consistency checks (Department vs JobTitle, Age vs Tenure)
  8. Derived fields, validate & export
"""
import re, json
import numpy as np
import pandas as pd

RAW = "data/raw_hr_data.csv"
OUT = "output/cleaned_hr_data"
TODAY = pd.Timestamp("2026-12-01")

log = []                                   # (step, action, rows/cells affected)
def note(step, action, n): log.append({"Step": step, "Action": action, "Affected": int(n)}); print(f"[{step}] {action}: {n}")

# ------------------------------------------------------------------ 1. LOAD
df = pd.read_csv(RAW, dtype=str, keep_default_na=False)   # read EVERYTHING as text; we decide types ourselves
raw_shape = df.shape
n_exact_raw = int(df.duplicated().sum())          # duplicates visible in the raw file itself
# treat blanks / placeholders as real missing values
MISSING_TOKENS = {"", " ", "N/A", "NA", "n/a", "nan", "NaN", "None", "null", "-"}
df = df.apply(lambda c: c.str.strip())
before_na = int(df.isin(MISSING_TOKENS).sum().sum())
df = df.replace(list(MISSING_TOKENS), np.nan)
raw_missing = df.isna().sum().to_dict()
note("1 Load", "Cells flagged as missing (blank / 'N/A' placeholders)", before_na)

# ------------------------------------------------------------------ 2. TEXT STANDARDISATION
for c in ["FirstName", "LastName", "Location"]:      # JobTitle keeps its original casing (e.g. 'HR Executive')
    df[c] = df[c].str.title()
df["Email"] = df["Email"].str.lower()
df["EmployeeID"] = df["EmployeeID"].str.upper()

dept_map = {"hr": "Human Resources", "human resources": "Human Resources",
            "enginering": "Engineering", "engineering": "Engineering",
            "sales": "Sales", "marketing": "Marketing", "finance": "Finance",
            "operations": "Operations", "customer support": "Customer Support"}
before = df["Department"].copy()
df["Department"] = df["Department"].str.lower().map(dept_map).where(df["Department"].notna())
note("2 Text", "Department values standardised (case/space/typo/alias)", (before.fillna("") != df["Department"].fillna("")).sum())

gender_map = {"m": "Male", "male": "Male", "f": "Female", "female": "Female", "other": "Other"}
before = df["Gender"].copy()
df["Gender"] = df["Gender"].str.lower().map(gender_map).where(df["Gender"].notna())
note("2 Text", "Gender values standardised (M/F/male/FEMALE -> Male/Female/Other)", (before.fillna("") != df["Gender"].fillna("")).sum())

before = df["EmploymentStatus"].copy()
df["EmploymentStatus"] = df["EmploymentStatus"].str.title()
note("2 Text", "EmploymentStatus case/whitespace fixed", (before != df["EmploymentStatus"]).sum())
note("2 Text", "Location / names / email converted to consistent case", len(df))

# ------------------------------------------------------------------ 3. DUPLICATES
n0 = len(df)
# Normalisation in step 2 turns 'near' duplicates (same person, different CASE) into exact ones.
# EmployeeID is the primary key, so one row per ID is kept.
note("3 Duplicates", "Exact duplicates already identical in the raw file", n_exact_raw)
note("3 Duplicates", "Near-duplicates (identical only after case/space normalisation)", df.duplicated().sum() - n_exact_raw)
df = df.drop_duplicates(keep="first")
extra = df.duplicated(subset="EmployeeID").sum()
df = df.drop_duplicates(subset="EmployeeID", keep="first")
note("3 Duplicates", "Additional rows with repeated EmployeeID removed", extra)
note("3 Duplicates", "Total rows removed", n0 - len(df))
assert df["EmployeeID"].is_unique

# ------------------------------------------------------------------ 4. DATA TYPES
# 4a. Hire date: try several explicit formats (day-first is the local convention)
def parse_date(s):
    if pd.isna(s): return pd.NaT
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%b %d, %Y"):
        try: return pd.to_datetime(s, format=fmt)
        except ValueError: continue
    return pd.NaT
df["HireDate"] = df["HireDate"].apply(parse_date)
note("4 Types", "HireDate converted to datetime (4 mixed formats unified to YYYY-MM-DD)", df["HireDate"].notna().sum())
note("4 Types", "HireDate unparseable -> NaT", df["HireDate"].isna().sum() - raw_missing["HireDate"])

# 4b. Salary: strip ₹, 'Rs.', 'INR', commas
sal_before = df["Salary"].copy()
# remove currency words/symbols FIRST (so 'Rs.' does not leave a stray '.'), then commas/spaces
df["Salary"] = pd.to_numeric(
    df["Salary"].str.replace(r"(?i)rs\.?|inr|₹", "", regex=True).str.replace(r"[,\s]", "", regex=True),
    errors="coerce")
note("4 Types", "Salary text with currency symbols/commas converted to numeric", sal_before.str.contains(r"[^\d\-]", na=False).sum())

# 4c. AbsenceDays: '8 days' -> 8
abs_before = df["AbsenceDays"].copy()
df["AbsenceDays"] = pd.to_numeric(df["AbsenceDays"].str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce")
note("4 Types", "AbsenceDays text ('8 days') converted to numeric", abs_before.str.contains("day", na=False).sum())

for c in ["Age", "PerformanceRating", "TrainingHours"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# ------------------------------------------------------------------ 5. INVALID VALUES  -> set to NaN, then impute in step 6
rules = {
    "Age":               (df["Age"] < 18) | (df["Age"] > 70),
    "PerformanceRating": ~df["PerformanceRating"].between(1, 5) & df["PerformanceRating"].notna(),
    "TrainingHours":     (df["TrainingHours"] < 0) | (df["TrainingHours"] > 200),
    "AbsenceDays":       (df["AbsenceDays"] < 0) | (df["AbsenceDays"] > 365),
    "Salary":            (df["Salary"] <= 0),
    "HireDate":          (df["HireDate"] > TODAY) | (df["HireDate"] < pd.Timestamp("1990-01-01")),
}
for col, mask in rules.items():
    note("5 Invalid", f"{col}: impossible values set to missing (range/logic rule)", mask.sum())
    df.loc[mask, col] = np.nan if col != "HireDate" else pd.NaT

# Salary outliers: IQR rule within department, flagged and winsorised (capped) – not deleted
df["SalaryOutlierFlag"] = False
for d, g in df.groupby("Department"):
    q1, q3 = g["Salary"].quantile([.25, .75]); iqr = q3 - q1
    hi = q3 + 3 * iqr                                   # 3*IQR = "extreme" outliers only
    m = (df["Department"] == d) & (df["Salary"] > hi)
    df.loc[m, "SalaryOutlierFlag"] = True
    df.loc[m, "Salary"] = np.nan                         # extreme (e.g. 99,999,999) = data-entry error -> re-impute
note("5 Invalid", "Salary extreme outliers (> Q3 + 3*IQR within dept) set to missing", df["SalaryOutlierFlag"].sum())

# Email format validation
email_ok = df["Email"].str.match(r"^[\w.\-]+@[\w\-]+\.[a-z]{2,}$", na=False)
bad_email = (~email_ok) & df["Email"].notna()
note("5 Invalid", "Malformed email addresses set to missing", bad_email.sum())
df.loc[bad_email, "Email"] = np.nan

# ------------------------------------------------------------------ 6. CROSS-FIELD CONSISTENCY (Department vs JobTitle)
# Department <- JobTitle (each title belongs to exactly one dept) – also fixes mismatches (step 7)
title_to_dept = {t: d for d, ts in {
    "Human Resources": ["HR Executive","HR Manager","Recruiter"],
    "Engineering": ["Software Engineer","Senior Engineer","Tech Lead"],
    "Sales": ["Sales Executive","Sales Manager","Account Manager"],
    "Marketing": ["Marketing Analyst","Content Specialist","Marketing Manager"],
    "Finance": ["Accountant","Financial Analyst","Finance Manager"],
    "Operations": ["Operations Associate","Operations Manager","Logistics Coordinator"],
    "Customer Support": ["Support Agent","Team Lead","Support Manager"]}.items() for t in ts}
mismatch = df["JobTitle"].map(title_to_dept).notna() & (df["JobTitle"].map(title_to_dept) != df["Department"])
note("6 Consistency", "Department conflicting with JobTitle -> corrected from JobTitle (title is more specific)", mismatch.sum())
df.loc[mismatch, "Department"] = df.loc[mismatch, "JobTitle"].map(title_to_dept)

# ------------------------------------------------------------------ 7. MISSING VALUES
# Department AND JobTitle both missing -> nothing to infer from; use the most common department (flagged by count)
both = df["Department"].isna() & df["JobTitle"].isna()
df.loc[both, "Department"] = df["Department"].mode()[0]
note("7 Missing", "Department missing together with JobTitle -> overall mode department", both.sum())

# JobTitle missing: most frequent title in the employee's department
def mode_fill(frame, col, by):
    m = frame.groupby(by)[col].transform(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    return frame[col].fillna(m)
n = df["JobTitle"].isna().sum(); df["JobTitle"] = mode_fill(df, "JobTitle", "Department"); note("7 Missing", "JobTitle imputed with department mode", n - df["JobTitle"].isna().sum())

# Department still missing & JobTitle known
n = df["Department"].isna().sum()
df["Department"] = df["Department"].fillna(df["JobTitle"].map(title_to_dept))
note("7 Missing", "Department imputed from JobTitle", n - df["Department"].isna().sum())

# Numeric columns: MEDIAN (robust to skew/outliers); salary by Department+JobTitle
n = df["Salary"].isna().sum()
df["SalaryImputedFlag"] = df["Salary"].isna()
df["Salary"] = df["Salary"].fillna(df.groupby(["Department", "JobTitle"])["Salary"].transform("median"))
df["Salary"] = df["Salary"].fillna(df.groupby("Department")["Salary"].transform("median"))
note("7 Missing", "Salary imputed with median of Department+JobTitle", n - df["Salary"].isna().sum())

for col, grp in {"Age": "Department", "PerformanceRating": "Department", "TrainingHours": "Department", "AbsenceDays": "Department"}.items():
    n = df[col].isna().sum()
    df[col] = df[col].fillna(df.groupby(grp)[col].transform("median")).round()
    note("7 Missing", f"{col} imputed with {grp} median", n - df[col].isna().sum())

# Categorical: mode (Gender, Education, Location) – Gender uses 'Not Specified' to avoid inventing identity
n = df["Gender"].isna().sum(); df["Gender"] = df["Gender"].fillna("Not Specified"); note("7 Missing", "Gender -> 'Not Specified' (not guessed)", n)
for col in ["Education", "Location"]:
    n = df[col].isna().sum(); df[col] = df[col].fillna(df[col].mode()[0]); note("7 Missing", f"{col} imputed with overall mode", n)

# HireDate missing: median hire date of the department (flagged)
n = df["HireDate"].isna().sum()
df["HireDateImputedFlag"] = df["HireDate"].isna()
# median date via day-ordinals (avoids datetime-unit pitfalls of casting to int64)
def median_date(s):
    return pd.Timestamp.fromordinal(int(s.dropna().map(pd.Timestamp.toordinal).median()))
med = df.groupby("Department")["HireDate"].agg(median_date)
df["HireDate"] = df["HireDate"].fillna(df["Department"].map(med))
note("7 Missing", "HireDate imputed with department median date (flagged)", n)

# Email missing/invalid: regenerate from the standard pattern firstname.lastname + numeric id
n = df["Email"].isna().sum()
fix = df["Email"].isna()
df.loc[fix, "Email"] = (df.loc[fix, "FirstName"].str.lower().fillna("unknown") + "." + df.loc[fix, "LastName"].str.lower().fillna("unknown")
                        + df.loc[fix, "EmployeeID"].str[3:].astype(int).sub(1001).astype(str) + "@company.com")
note("7 Missing", "Email rebuilt from company naming pattern", n)

# Names missing ('N/A') – cannot be inferred; mark clearly
n = df["FirstName"].isna().sum(); df["FirstName"] = df["FirstName"].fillna("Unknown"); note("7 Missing", "FirstName placeholder 'Unknown' (cannot be inferred)", n)

# ------------------------------------------------------------------ 8. DERIVED FIELDS + AGE/TENURE LOGIC CHECK
df["Age"] = df["Age"].astype(int); df["PerformanceRating"] = df["PerformanceRating"].astype(int)
df["TrainingHours"] = df["TrainingHours"].astype(int); df["AbsenceDays"] = df["AbsenceDays"].astype(int)
df["Salary"] = df["Salary"].round(0).astype(int)
df["TenureYears"] = ((TODAY - df["HireDate"]).dt.days / 365.25).round(1)
# logic check: nobody can be hired before 18 -> Age must be >= tenure + 18.
# Only values we IMPUTED can violate this (originals are consistent), so lift them minimally.
too_young = (df["Age"] - df["TenureYears"]) < 18
note("8 Consistency", "Imputed Age implying hire before age 18 -> raised to TenureYears+18", too_young.sum())
df.loc[too_young, "Age"] = np.ceil(df.loc[too_young, "TenureYears"] + 18).astype(int)
df["FullName"] = df["FirstName"] + " " + df["LastName"]
df["AgeGroup"] = pd.cut(df["Age"], [17, 29, 39, 49, 70], labels=["18-29", "30-39", "40-49", "50+"])
df["SalaryBand"] = pd.qcut(df["Salary"], 4, labels=["Low", "Mid-Low", "Mid-High", "High"])

df = df.sort_values("EmployeeID").reset_index(drop=True)
df["HireDate"] = df["HireDate"].dt.strftime("%Y-%m-%d")

# ------------------------------------------------------------------ 9. VALIDATION
checks = {
    "No duplicate EmployeeID": df["EmployeeID"].is_unique,
    "No missing values": int(df.isna().sum().sum()) == 0,
    "Age within 18-70": df["Age"].between(18, 70).all(),
    "PerformanceRating within 1-5": df["PerformanceRating"].between(1, 5).all(),
    "Salary > 0": (df["Salary"] > 0).all(),
    "TrainingHours >= 0": (df["TrainingHours"] >= 0).all(),
    "No future hire dates": (pd.to_datetime(df["HireDate"]) <= TODAY).all(),
    "Valid email format": df["Email"].str.match(r"^[\w.\-]+@[\w\-]+\.[a-z]{2,}$").all(),
    "Dept values valid (7)": df["Department"].nunique() == 7,
    "Gender values valid": set(df["Gender"]) <= {"Male", "Female", "Other", "Not Specified"},
    "Title/Department consistent": (df["JobTitle"].map(title_to_dept) == df["Department"]).all(),
    "Age - Tenure >= 18": ((df["Age"] - df["TenureYears"]) >= 18).all(),
}
for k, v in checks.items(): print(("PASS " if v else "FAIL ") + k)

df.to_csv(OUT + ".csv", index=False)
with pd.ExcelWriter(OUT + ".xlsx", engine="openpyxl") as xw:
    df.to_excel(xw, "Cleaned_Data", index=False)
    pd.DataFrame(log).to_excel(xw, "Cleaning_Log", index=False)
    df.describe().round(2).to_excel(xw, "Summary_Stats")
    pd.DataFrame({"Check": checks.keys(), "Passed": checks.values()}).to_excel(xw, "Validation", index=False)

json.dump({"raw_shape": raw_shape, "clean_shape": df.shape, "raw_missing": raw_missing, "log": log,
           "checks": {k: bool(v) for k, v in checks.items()}}, open("output/cleaning_summary.json", "w"), indent=1, default=str)
print("\nRaw:", raw_shape, "-> Clean:", df.shape)
