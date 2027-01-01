# Sommelier AI
## Run
    pip install -r requirements.txt
    export GEMINI_API_KEY=...        # PowerShell: $env:GEMINI_API_KEY="..."
    uvicorn api.index:app --reload   # open http://127.0.0.1:8000
    python test_app.py               # needs: pip install httpx
Without a key the app still ranks and shows a rule-based explanation.
## Deploy (Vercel)
1. Get a key from Google AI Studio.
2. Push this folder to GitHub (never commit .env).
3. Vercel > Add New Project > import the repo.
4. Add GEMINI_API_KEY under Environment Variables, then Deploy.
5. Test both directions and "Explain this pairing" on the public URL.
