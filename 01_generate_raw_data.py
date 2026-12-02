"""
01_generate_raw_data.py
-----------------------
Simulates a realistic (but deliberately MESSY) HR dataset.
A fixed random seed makes the output reproducible.

Injected data-quality problems (so the cleaning step has real work to do):
  - duplicate employee records (exact + near duplicates)
  - missing values in several columns
  - inconsistent text casing / extra whitespace / typos in Department, Gender, etc.
  - mixed date formats
  - salary stored as text with currency symbols / commas
  - impossible values (negative salary, age 150, rating 9, future hire date)
  - invalid email addresses
  - tenure / performance values stored as text
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # reproducible
N = 1000

first = ["Aarav","Priya","Rahul","Sneha","Vikram","Ananya","Karthik","Divya","Arjun","Meera",
         "Rohan","Kavya","Suresh","Lakshmi","Manoj","Pooja","Naveen","Deepa","Ravi","Swathi",
         "John","Emily","Michael","Sarah","David","Jessica","Daniel","Laura","James","Emma"]
last  = ["Kumar","Sharma","Iyer","Reddy","Nair","Patel","Singh","Das","Menon","Gupta",
         "Rao","Pillai","Verma","Joshi","Mehta","Smith","Johnson","Brown","Taylor","Wilson"]

depts = {"Human Resources":(25000,70000),"Engineering":(45000,140000),"Sales":(30000,100000),
         "Marketing":(32000,90000),"Finance":(40000,110000),"Operations":(28000,85000),
         "Customer Support":(22000,60000)}
titles = {"Human Resources":["HR Executive","HR Manager","Recruiter"],
          "Engineering":["Software Engineer","Senior Engineer","Tech Lead"],
          "Sales":["Sales Executive","Sales Manager","Account Manager"],
          "Marketing":["Marketing Analyst","Content Specialist","Marketing Manager"],
          "Finance":["Accountant","Financial Analyst","Finance Manager"],
          "Operations":["Operations Associate","Operations Manager","Logistics Coordinator"],
          "Customer Support":["Support Agent","Team Lead","Support Manager"]}
locations = ["Chennai","Bengaluru","Mumbai","Hyderabad","Delhi"]
edu = ["High School","Bachelor's","Master's","PhD"]

rows = []
for i in range(N):
    d = rng.choice(list(depts))
    lo, hi = depts[d]
    age = int(rng.integers(21, 60))
    # Hire date: between 2012-01-01 and 2026-06-30, but never before the employee turned 18
    earliest = max(pd.Timestamp("2012-01-01"), pd.Timestamp("2026-12-01") - pd.Timedelta(days=int((age-18)*365)))
    span = max((pd.Timestamp("2026-06-30") - earliest).days, 1)
    hire = earliest + pd.Timedelta(days=int(rng.integers(0, span)))
    f, l = rng.choice(first), rng.choice(last)
    rows.append({
        "EmployeeID": f"EMP{1001+i}",
        "FirstName": f, "LastName": l,
        "Email": f"{f.lower()}.{l.lower()}{i}@company.com",
        "Gender": rng.choice(["Male","Female","Other"], p=[.52,.45,.03]),
        "Age": age,
        "Department": d,
        "JobTitle": rng.choice(titles[d]),
        "Location": rng.choice(locations),
        "Education": rng.choice(edu, p=[.1,.5,.32,.08]),
        "HireDate": hire,
        "Salary": int(rng.integers(lo, hi)),
        "PerformanceRating": int(rng.choice([1,2,3,4,5], p=[.05,.12,.45,.28,.10])),
        "TrainingHours": int(rng.integers(0, 80)),
        "AbsenceDays": int(rng.integers(0, 25)),
        "EmploymentStatus": rng.choice(["Active","Resigned","Terminated"], p=[.82,.14,.04]),
    })
df = pd.DataFrame(rows)

# ---------------- inject mess ----------------
for c in ["Age","PerformanceRating","TrainingHours","AbsenceDays"]:
    df[c] = df[c].astype(object)
def pick(frac): return rng.choice(df.index, size=int(N*frac), replace=False)

# 1. inconsistent categorical text
for idx in pick(.12):
    df.loc[idx,"Department"] = rng.choice([df.loc[idx,"Department"].upper(),
                                           df.loc[idx,"Department"].lower(),
                                           "  "+df.loc[idx,"Department"]+" "])
df.loc[pick(.03),"Department"] = "Enginering"          # typo
df.loc[pick(.03),"Department"] = "HR"                  # alias
for idx in pick(.15):
    df.loc[idx,"Gender"] = rng.choice(["M","F","male","FEMALE","female "," Male"])
for idx in pick(.08):
    df.loc[idx,"Location"] = df.loc[idx,"Location"].lower()
df.loc[pick(.04),"EmploymentStatus"] = "active "

# 2. mixed date formats
df["HireDate"] = df["HireDate"].astype(object)
for idx in pick(.5):
    t = pd.Timestamp(df.loc[idx,"HireDate"])
    df.loc[idx,"HireDate"] = rng.choice([t.strftime("%d/%m/%Y"), t.strftime("%b %d, %Y"),
                                         t.strftime("%d-%m-%Y")])
for idx in df.index:
    if isinstance(df.loc[idx,"HireDate"], pd.Timestamp):
        df.loc[idx,"HireDate"] = df.loc[idx,"HireDate"].strftime("%Y-%m-%d")

# 3. salary as text with symbols
df["Salary"] = df["Salary"].astype(object)
for idx in pick(.25):
    s = df.loc[idx,"Salary"]
    df.loc[idx,"Salary"] = rng.choice([f"₹{s:,}", f"Rs. {s:,}", f"{s:,}", f"{s} INR"])

# 4. impossible values
bad = pick(.01); df.loc[bad,"Age"] = rng.choice([150, 5, -3, 999], size=len(bad))
bad = pick(.01); df.loc[bad,"PerformanceRating"] = 9
bad = pick(.01); df.loc[bad,"TrainingHours"] = -10
df.loc[pick(.01),"HireDate"] = "2031-05-14"            # future date
bad = pick(.008); df.loc[bad,"Salary"] = -45000        # negative salary
bad = pick(.006); df.loc[bad,"Salary"] = 99999999      # outlier

# 5. invalid emails
for idx in pick(.03):
    df.loc[idx,"Email"] = rng.choice(["not-an-email","john@@company","missing.domain@","  "])

# 6. text numbers
df["AbsenceDays"] = df["AbsenceDays"].astype(object)
bad = pick(.04); df.loc[bad,"AbsenceDays"] = [f"{v} days" for v in df.loc[bad,"AbsenceDays"]]
df["TrainingHours"] = df["TrainingHours"].astype(object)

# 7. missing values (different rates per column)
for col, frac in {"Age":.06,"Gender":.04,"Education":.07,"Salary":.05,
                  "PerformanceRating":.09,"TrainingHours":.05,"Location":.03,
                  "Email":.02,"AbsenceDays":.04,"JobTitle":.02}.items():
    df.loc[pick(frac), col] = np.nan
df.loc[pick(.02),"Department"] = ""                    # blank string
df.loc[pick(.02),"FirstName"] = "N/A"

# 8. duplicates (exact + near-duplicate with different case)
exact = df.sample(30, random_state=1)
near  = df.sample(15, random_state=2).copy()
near["FirstName"] = near["FirstName"].astype(str).str.upper()
near["Email"] = near["Email"].astype(str).str.upper()
df = pd.concat([df, exact, near], ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("/home/claude/hr_project/data/raw_hr_data.csv", index=False)
print("Raw dataset written:", df.shape)
