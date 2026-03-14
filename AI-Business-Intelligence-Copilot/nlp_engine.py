def interpret_question(question):

q = question.lower()

# Top product intent
if ("product" in q or "item" in q) and ("sell" in q or "top" in q or "best" in q):
    return "TOP_PRODUCT"

# Best region intent
elif ("region" in q or "area" in q or "location" in q) and ("revenue" in q or "sales" in q or "highest" in q):
    return "BEST_REGION"

# Revenue prediction intent
elif ("predict" in q or "forecast" in q or "estimate" in q) and ("revenue" in q or "sales" in q):
    return "PREDICT_REVENUE"

else:
    return "UNKNOWN"