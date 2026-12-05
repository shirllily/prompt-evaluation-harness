import os
from google import genai

# 1. COMPANY INFORMATION

company_context = """
4SightAI is a Generative AI company that builds
production-ready, large-scale AI platforms for
governments and enterprises.

It specializes in domain-specific Large Language
Models (LLMs), AI agents, and real-time decision systems.

Locations:
Hyderabad, Vijayawada and US West Coast.

Major projects:
AI4AP (AI4AndhraPolice), CCTV360Grid and 4S CoreAstrum.

Hyderabad office:
ForesightAI Technologies Private Limited,
S.V's Srikar Heights, Somajiguda,
Hyderabad, Telangana 500082, India.
"""

# 2. CONNECT TO GEMINI

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)


# 3. GENERATE AI RESPONSE

def generate_response(prompt):

    full_prompt = f"""
    You are an AI assistant for 4SightAI.

    Answer the question using only the company
    information provided below.

    Company information:
    {company_context}

    Question: {prompt}

    If the information is unavailable, say:
    I don't have that information.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=full_prompt
    )

    return response.text


# 4. TEST CASES

test_cases = [

    {
        "prompt": "What is 4SightAI?",
        "expected": "4SightAI is a Generative AI company"
    },

    {
        "prompt": "What work do they do?",
        "expected": "AI platforms for governments and enterprises"
    },

    {
        "prompt": "Where are their branches?",
        "expected": "Hyderabad, Vijayawada and US West Coast"
    },

    {
        "prompt": "Where is their Hyderabad office?",
        "expected": "Somajiguda, Hyderabad"
    },

    {
        "prompt": "What are their major projects?",
        "expected": "AI4AP, CCTV360Grid and 4S CoreAstrum"
    }

]


# 5. EVALUATE RESPONSE

def evaluate_response(actual, expected):

    actual = actual.lower().strip()
    expected = expected.lower().strip()

    if expected in actual:
        return "PASS"
    else:
        return "FAIL"


# 6. RUN EVALUATION

passed = 0
failed = 0

for case in test_cases:

    actual = generate_response(case["prompt"])

    result = evaluate_response(
        actual,
        case["expected"]
    )

    print("\nPrompt:", case["prompt"])
    print("Expected:", case["expected"])
    print("Actual:", actual)
    print("Result:", result)

    if result == "PASS":
        passed += 1
    else:
        failed += 1


# 7. FINAL REPORT

total = len(test_cases)

accuracy = (passed / total) * 100

print("\n===== EVALUATION REPORT =====")
print("Total Tests:", total)
print("Passed:", passed)
print("Failed:", failed)
print("Pass Rate:", accuracy, "%")