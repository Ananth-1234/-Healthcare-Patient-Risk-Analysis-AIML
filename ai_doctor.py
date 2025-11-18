# ai_doctor.py
# Run: py ai_doctor.py (sample)
import os

OPENAI_KEY = os.getenv("OPENAI_API_KEY")

def generate_recommendation_local(age, condition, meds, pred):
    age_text = f"{int(age)}-year-old" if (age is not None and str(age).isdigit()) else f"Age: {age}"
    rec = (f"Recommendation (AI assistant): The predicted result is '{pred}'. For a {age_text} patient with {condition} on {meds}, "
           "confirm the test with appropriate lab tests, review medication adherence, and schedule a follow-up with the treating physician. "
           "If the result is abnormal, consider specialist referral based on the condition.")
    actions = [
        "Confirm test with gold-standard lab tests within 1 week.",
        "Review and record current medication and adherence.",
        "If abnormal, refer to specialist and schedule follow-up within 2-4 weeks."
    ]
    return rec, actions

def generate_recommendation(age, condition, meds, pred):
    # Prefer local safe template. If you want OpenAI, uncomment the block and ensure API key set.
    return generate_recommendation_local(age, condition, meds, pred)

if __name__ == "__main__":
    s, actions = generate_recommendation(65, "Type II Diabetes", "Metformin", "Abnormal - Elevated HbA1c")
    print(s)
    print("\nActionable advice:")
    for a in actions:
        print("-", a)
