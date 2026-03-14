def generate_insights(df):

    total_revenue = df["revenue"].sum()

    avg_revenue = df["revenue"].mean()

    top_region = df.groupby("region")["revenue"].sum().idxmax()

    top_product = df.groupby("product")["quantity"].sum().idxmax()

    insights = {

        "Total Revenue": total_revenue,
        "Average Revenue": round(avg_revenue,2),
        "Top Region": top_region,
        "Top Product": top_product

    }

    return insights