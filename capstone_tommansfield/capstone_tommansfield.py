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

AI Disclosure: [What, if anything, you used AI for]
"""

import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter

sns.set_theme(style="whitegrid")
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#9c9c9c"

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("charts", exist_ok=True)

DATA_FILE = "data/capstone_it_helpdesk.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

df = df[pd.to_numeric(df["ticket_id"], errors="coerce").notna()].copy()
df["ticket_id"] = df["ticket_id"].astype(int)

before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

raw_dates = df["opened_date"].astype("string").str.strip()
parsed = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
parsed = parsed.fillna(pd.to_datetime(raw_dates, format="%m/%d/%Y", errors="coerce"))
parsed = parsed.fillna(pd.to_datetime(raw_dates, format="%B %d %Y", errors="coerce"))
df["opened_date"] = parsed
print("Unreadable dates set to NaT:", df["opened_date"].isna().sum())

df["billed_amount"] = (
    df["billed_amount"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

df["sla_credit"] = df["billed_amount"] < 0

before = len(df)
df = df[(df["resolution_hours"] > 0) & (df["resolution_hours"] != 9999)]
print(f"Removed {before - len(df)} rows with impossible resolution hours")

df["category"] = df["category"].str.strip().str.title()
print(df["category"].value_counts())
df["category"] = df["category"].replace({"Netwrok": "Network", "Hard Ware": "Hardware"})

for col in ["priority", "channel", "client_size"]:
    df[col] = df[col].str.strip().str.title()

df["channel"] = df["channel"].fillna("Unknown")

print("Tickets with no satisfaction score:", df["satisfaction"].isna().sum())

print("Clean shape:", df.shape)

df["month"] = df["opened_date"].dt.month
df["quarter"] = df["opened_date"].dt.quarter

SLA_TARGET = {"Critical": 4, "High": 8}
df["sla_target_hours"] = df["priority"].map(SLA_TARGET)

df["gross_billed"] = df["billed_amount"].clip(lower=0)

print("\nDescriptive stats (clean):")
print(df.describe())
print("\nTickets by priority:")
print(df["priority"].value_counts())

q1 = df.groupby("category").agg(
    tickets=("ticket_id", "count"),
    median_hours=("resolution_hours", "median"),
)
q1["share_pct"] = q1["tickets"] / q1["tickets"].sum() * 100
q1 = q1.sort_values("tickets", ascending=True)
print("\nQ1 — Volume and fix time by category:")
print(q1.sort_values("tickets", ascending=False).round(1))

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

gross = df["gross_billed"].sum()
credits = -df.loc[df["sla_credit"], "billed_amount"].sum()
print(f"\nQ2 — Gross billing: ${gross:,.0f}")
print(f"Q2 — SLA credits given back: ${credits:,.0f} "
      f"({credits / gross * 100:.1f}% of gross) on {df['sla_credit'].sum():,} tickets")

urgent = df[df["priority"].isin(["High", "Critical"])]
breach_by_priority = urgent.groupby("priority")["sla_credit"].mean() * 100
print("Q2 — Share of urgent tickets that missed SLA (%):")
print(breach_by_priority.round(1))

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
growth_credits = (q4["credits"].iloc[-1] / q4["credits"].iloc[0] - 1) * 100
growth_tickets = (q4["tickets"].iloc[-1] / q4["tickets"].iloc[0] - 1) * 100
print(f"Q1 -> Q4: credits {growth_credits:+.0f}%, tickets {growth_tickets:+.0f}%")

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

df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")