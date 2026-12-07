"""
ISM2411 Capstone — IT Help Desk Tickets Analysis
Author: Tom Mansfield
Date:   5 December 2026

Business Questions:
  1. What breaks most? Which ticket categories make up the biggest share of
     volume, and how long does each take to fix?
  2. What does slow service cost? How much billing is given back as SLA
     credits (the negative Billed Amount rows), and which categories cause it?
  3. Does slow resolution hurt customer satisfaction, and at what point
     does the drop become serious?
  4. Is the cost of slow service growing? How did SLA credits change
     quarter over quarter in 2025, compared with ticket volume?

AI Disclosure: I chose the business questions, wrote the analysis code, made
  the charts, wrote the report, and recorded the video myself. I used Claude
  afterward to draft code comments and the README, check my work, and upload
  the project to GitHub.
"""

import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter

# Chart style and colors: blue for regular bars, orange to highlight, gray for reference lines
sns.set_theme(style="whitegrid")
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#9c9c9c"

# Run from the script's own folder so the data/ and charts/ paths work on any computer
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("charts", exist_ok=True)

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_it_helpdesk.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names
# Reason: lowercase names with underscores are consistent and easier to type without errors
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Drop rows whose ticket ID is not a number
# Reason: every real ticket has a numeric ID, so anything else is not a ticket
df = df[pd.to_numeric(df["ticket_id"], errors="coerce").notna()].copy()
df["ticket_id"] = df["ticket_id"].astype(int)

# Remove exact duplicate rows
# Reason: a ticket entered twice would inflate ticket counts, billing and SLA credits
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

# Parse opened_date, trying each format found in the file; junk like "TBD" becomes NaT
# Reason: trying all three formats saves real dates that were just typed differently. Rows
# with no usable date are kept because only the quarterly question (Q4) needs a date
raw_dates = df["opened_date"].astype("string").str.strip()
parsed = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
parsed = parsed.fillna(pd.to_datetime(raw_dates, format="%m/%d/%Y", errors="coerce"))
parsed = parsed.fillna(pd.to_datetime(raw_dates, format="%B %d %Y", errors="coerce"))
df["opened_date"] = parsed
print("Unreadable dates set to NaT:", df["opened_date"].isna().sum())

# Convert billed_amount from text like "$1,299.00" to a number
# Reason: text cannot be added up or compared, so billing totals would be impossible
df["billed_amount"] = (
    df["billed_amount"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Flag negative bills as SLA credits instead of deleting them
# Reason: a negative bill is money returned to a client for slow service, which Q2 and Q4 measure
df["sla_credit"] = df["billed_amount"] < 0

# Remove tickets with resolution hours of 0 or less, or exactly 9999
# Reason: a fix cannot take zero time and 9999 is a placeholder; both would distort fix times
before = len(df)
df = df[(df["resolution_hours"] > 0) & (df["resolution_hours"] != 9999)]
print(f"Removed {before - len(df)} rows with impossible resolution hours")

# Fix category typos: spaces and capitals first, then the misspellings value_counts() shows
# Reason: "Netwrok" and "Network" would otherwise be counted as two different categories
df["category"] = df["category"].str.strip().str.title()
print(df["category"].value_counts())
df["category"] = df["category"].replace({"Netwrok": "Network", "Hard Ware": "Hardware"})

# Clean up spaces and capitals in the other text columns
# Reason: the same value typed two ways would split into separate groups
for col in ["priority", "channel", "client_size"]:
    df[col] = df[col].str.strip().str.title()

# Label blank channels "Unknown"
# Reason: the rest of the ticket is still valid, so there is no need to lose the row
df["channel"] = df["channel"].fillna("Unknown")

# Leave blank satisfaction scores blank
# Reason: the client gave no score, so filling one in would invent an opinion
print("Tickets with no satisfaction score:", df["satisfaction"].isna().sum())

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Month and quarter the ticket was opened (the quarter is used in Q4)
df["month"] = df["opened_date"].dt.month
df["quarter"] = df["opened_date"].dt.quarter

# Hours allowed before a credit is owed: 4 for Critical, 8 for High (no target for the others)
SLA_TARGET = {"Critical": 4, "High": 8}
df["sla_target_hours"] = df["priority"].map(SLA_TARGET)

# Billing before credits: negative amounts count as 0
df["gross_billed"] = df["billed_amount"].clip(lower=0)

# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nTickets by priority:")
print(df["priority"].value_counts())

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# What breaks most? Which ticket categories make up the biggest share of
# volume, and how long does each take to fix?

# Count tickets and find the median fix time per category; the median is used
# so a few very long tickets do not skew the typical time
q1 = df.groupby("category").agg(
    tickets=("ticket_id", "count"),
    median_hours=("resolution_hours", "median"),
)
q1["share_pct"] = q1["tickets"] / q1["tickets"].sum() * 100
q1 = q1.sort_values("tickets", ascending=True)
print("\nQ1 — Volume and fix time by category:")
print(q1.sort_values("tickets", ascending=False).round(1))

# Chart: tickets per category, with the slowest category to fix in orange
slowest = q1["median_hours"].idxmax()
colors = [ORANGE if cat == slowest else BLUE for cat in q1.index]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(q1.index, q1["tickets"], color=colors)
for i, (count, hours) in enumerate(zip(q1["tickets"], q1["median_hours"])):
    ax.text(count + 10, i, f"{count:,} tickets · median fix {hours:.1f} h",
            va="center", fontsize=9, color="#191919")
ax.set_xlim(0, q1["tickets"].max() * 1.45)
plt.title("Password Resets Are the Most Common Ticket; Security Takes the Longest to Fix")
plt.xlabel("Number of tickets (2025)")
plt.ylabel("Ticket category")
plt.tight_layout()
plt.savefig("charts/q1_tickets_by_category.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: The top category is Password Reset, which has a median 0.8 hour fix time,
# followed by Software with median 6.6 hours, and Hardware with median 17.6 hours.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# What does slow service cost? How much billing is given back as SLA
# credits (the negative Billed Amount rows), and which categories cause it?

# Total billing and total credits; the minus sign turns credits into a positive dollar amount
gross = df["gross_billed"].sum()
credits = -df.loc[df["sla_credit"], "billed_amount"].sum()
print(f"\nQ2 — Gross billing: ${gross:,.0f}")
print(f"Q2 — SLA credits given back: ${credits:,.0f} "
      f"({credits / gross * 100:.1f}% of gross) on {df['sla_credit'].sum():,} tickets")

# Share of High and Critical tickets that led to a credit
urgent = df[df["priority"].isin(["High", "Critical"])]
breach_by_priority = urgent.groupby("priority")["sla_credit"].mean() * 100
print("Q2 — Share of urgent tickets that missed SLA (%):")
print(breach_by_priority.round(1))

# Credits by category: total dollars, number of tickets, and share of all credits
q2 = (
    df[df["sla_credit"]]
    .groupby("category")["billed_amount"]
    .agg(credit_total="sum", credit_tickets="count")
)
q2["credit_total"] = -q2["credit_total"]
q2["share_pct"] = q2["credit_total"] / q2["credit_total"].sum() * 100
q2 = q2.sort_values("credit_total", ascending=True)
print("Q2 — SLA credits by category:")
print(q2.sort_values("credit_total", ascending=False).round(1))

# Chart: credits per category, with the three most expensive in orange
top3 = q2.sort_values("credit_total", ascending=False).index[:3]
colors = [ORANGE if cat in top3 else BLUE for cat in q2.index]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(q2.index, q2["credit_total"], color=colors)
for i, (amt, pct) in enumerate(zip(q2["credit_total"], q2["share_pct"])):
    ax.text(amt + 200, i, f"${amt:,.0f} ({pct:.0f}%)", va="center", fontsize=9)
ax.set_xlim(0, q2["credit_total"].max() * 1.25)
ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
plt.title("Network, Hardware and Security Cause Most SLA Credits")
plt.xlabel("SLA credits refunded to clients (USD, 2025)")
plt.ylabel("Ticket category")
plt.tight_layout()
plt.savefig("charts/q2_sla_credits_by_category.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: $111,763 in SLA credits were refunded on 728 overdue tickets, which was 5.1%
# of gross billing. Network and Security were the leading causes.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Does slow resolution hurt customer satisfaction, and at what point
# does the drop become serious?

# Group tickets into fix-time bands, then get the average score, the number of
# surveys, and the percent of low scores (1 or 2) in each band
bins = [0, 1, 4, 8, 24, 72, float("inf")]
labels = ["Under 1 h", "1–4 h", "4–8 h", "8–24 h", "1–3 days", "Over 3 days"]
df["fix_time_band"] = pd.cut(df["resolution_hours"], bins=bins, labels=labels)
q3 = df.groupby("fix_time_band", observed=True).agg(
    avg_satisfaction=("satisfaction", "mean"),
    surveys=("satisfaction", "count"),

    pct_low=("satisfaction", lambda s: (s.dropna() <= 2).mean() * 100),
)
print("\nQ3 — Satisfaction by fix time:")
print(q3.round(2))

# Chart: average satisfaction per band, with a dashed line for the overall average
overall = df["satisfaction"].mean()
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(q3.index.astype(str), q3["avg_satisfaction"], color=BLUE, width=0.6)
for i, val in enumerate(q3["avg_satisfaction"]):
    ax.text(i, val + 0.05, f"{val:.2f}", ha="center", fontsize=10)
ax.axhline(overall, color=GRAY, linestyle="--", linewidth=1.5)
ax.text(len(q3) - 0.5, overall + 0.08, f"All tickets: {overall:.2f}",
        ha="right", fontsize=9, color="#666666")
ax.set_ylim(1, 5.3)
plt.title("Satisfaction Falls Steadily the Longer a Ticket Stays Open")
plt.xlabel("Time to resolve the ticket")
plt.ylabel("Average satisfaction score (1–5)")
plt.tight_layout()
plt.savefig("charts/q3_satisfaction_by_fix_time.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: After 8 hours, customer satisfaction falls under the mean score of tickets.
# Satisfaction falls drastically after 1 day.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Is the cost of slow service growing? How did SLA credits change
# quarter over quarter in 2025, compared with ticket volume?

# Use only tickets with a valid date, then total tickets and credits for each quarter
dated = df[df["opened_date"].notna()]
q4 = dated.groupby("quarter").agg(
    tickets=("ticket_id", "count"),
    credits=("billed_amount", lambda s: -s[s < 0].sum()),
)
q4["credit_per_100_tickets"] = q4["credits"] / q4["tickets"] * 100
q4["credits_change_pct"] = q4["credits"].pct_change() * 100
q4.index = ["Q1", "Q2", "Q3", "Q4"]
print("\nQ4 — SLA credits by quarter:")
print(q4.round(1))
# Percent growth from Q1 to Q4 for credits and for ticket volume
growth_credits = (q4["credits"].iloc[-1] / q4["credits"].iloc[0] - 1) * 100
growth_tickets = (q4["tickets"].iloc[-1] / q4["tickets"].iloc[0] - 1) * 100
print(f"Q1 -> Q4: credits {growth_credits:+.0f}%, tickets {growth_tickets:+.0f}%")

# Chart: credits per quarter, with Q4 in orange
colors = [BLUE, BLUE, BLUE, ORANGE]
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(q4.index, q4["credits"], color=colors, width=0.6)
for i, (amt, n) in enumerate(zip(q4["credits"], q4["tickets"])):
    ax.text(i, amt + 500, f"${amt:,.0f}\n{n:,} tickets", ha="center", fontsize=9)
ax.set_ylim(0, q4["credits"].max() * 1.2)
ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
plt.title("SLA Credits Rose Every Quarter of 2025, Faster Than Ticket Volume")
plt.xlabel("Quarter of 2025")
plt.ylabel("SLA credits refunded (USD)")
plt.tight_layout()
plt.savefig("charts/q4_sla_credits_by_quarter.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: The cost of slow service does grow through the year, as shown in the amount
# of SLA credits refunded each quarter.

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")