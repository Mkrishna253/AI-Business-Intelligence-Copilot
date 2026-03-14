from data_pipeline import load_data
from feature_engineering import feature_engineering, detect_leakage_risk
from train_model import train_model
from ai_copilot import answer_question
from insight_engine import generate_insights
from eda_analysis import run_eda

def main():

    print("AI Business Intelligence Copilot")

    run_eda_choice = input("\nRun EDA first? (y/n): ").strip().lower()
    if run_eda_choice == "y":
        run_eda("data.csv")

    # Load dataset
    df = load_data()

    leakage_report = detect_leakage_risk(df, target_col="revenue", corr_threshold=0.9)
    if leakage_report["risky_features"]:
        print("\nLeakage Risk Check")
        print("----------------------")
        print("High-correlation features detected with target 'revenue':")
        for item in leakage_report["risky_features"]:
            print(
                f"- {item['feature']}: correlation={item['correlation_with_target']:.4f}"
            )
        print("These features may leak target information. Validate feature definitions before deployment.")
    else:
        print("\nLeakage Risk Check: no high-correlation numeric leakage signals found.")

    print("\nGenerating Business Insights")

    insights = generate_insights(df)

    for key, value in insights.items():
        print(f"{key}: {value}")

    # Create ML features
    X, y = feature_engineering(df, target_col="revenue", drop_leakage=True, corr_threshold=0.9)

    # Train ML model
    model = train_model(X, y)

    print("\nAsk business questions (type 'exit' to stop)")

    while True:

        question = input("\nQuestion: ")

        if question.lower() == "exit":
            break

        answer = answer_question(question, df, model)

        print("AI Insight:\n", answer)

if __name__ == "__main__":
    main()