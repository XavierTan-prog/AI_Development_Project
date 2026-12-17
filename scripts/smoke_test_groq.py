import os, json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])
resp = client.chat.completions.create(
    model=os.environ["GROQ_MODEL"],
    messages=[{"role": "user", "content":
        'Reply in JSON: {"question": "...", "options": ["a","b","c","d"], "answer_index": 0}'}],
    response_format={"type": "json_object"},
)
print(json.loads(resp.choices[0].message.content))