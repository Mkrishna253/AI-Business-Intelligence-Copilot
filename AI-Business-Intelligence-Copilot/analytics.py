def revenue_by_region(df):

    return df.groupby("region")["revenue"].sum()

def revenue_by_product(df):

    return df.groupby("product")["revenue"].sum()