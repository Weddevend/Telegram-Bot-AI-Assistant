"""Safe dependency and public model-capability checks. Never prints credentials."""
import argparse
import importlib.util
import os
import shutil
import sys
from .storage import find_soffice


def explain_rate_limit(exc=None, model=None) -> str:
    """Tell an empty daily quota from a busy model. Asking OpenRouter about the key is free."""
    import httpx
    from .llm import OPENROUTER, provider
    kind = provider(model or os.getenv('MODEL_NAME', '').strip())
    if kind == 'gemini':
        return ('Your limits: https://aistudio.google.com/rate-limit (the daily one resets at midnight '
                'Pacific time, 13:00 in Almaty in winter).')
    if kind == 'anthropic':
        return 'Your limits and balance: https://platform.claude.com/settings/limits'
    if (os.getenv('LLM_BASE_URL') or OPENROUTER) != OPENROUTER:
        return 'Rate limit of your provider.'
    try:
        response = httpx.get(OPENROUTER + '/key', timeout=20,
                             headers={'Authorization': 'Bearer ' + os.getenv('OPENROUTER_API_KEY', '').strip()})
        response.raise_for_status()
        quota = response.json()['data']['free_model_daily_requests']
        used, limit, left = quota['used'], quota['limit'], quota['remaining']
    except Exception:
        return 'Could not read the quota from OpenRouter.'
    line = f'Free requests today: {used} of {limit} used, {left} left.'
    if left <= 0:
        return line + ' The daily quota is EMPTY; it is counted per UTC day, so try after 00:00 UTC.'
    if exc is None:
        return line
    return line + ' The quota is fine: the MODEL IS BUSY or you sent over 20 requests in a minute. Try another model.'


def probe(model, timeout=60):
    """Send one small request. Returns (seconds, whether a correct tool call came back, error)."""
    import time
    from types import SimpleNamespace
    from langchain_core.tools import tool
    from .llm import api_key, make_llm

    @tool
    def calculate(expression: str) -> str:
        """Exact arithmetic."""
        return expression

    llm = make_llm(SimpleNamespace(model=model, api_key=api_key(model)),
                   timeout=timeout, max_retries=0)
    started = time.monotonic()
    try:
        answer = llm.bind_tools([calculate]).invoke('Use the tool to compute 48500+73250.')
    except Exception as exc:
        return time.monotonic() - started, False, exc
    called = any(c['name'] == 'calculate' and '48500' in str(c['args']) for c in answer.tool_calls)
    return time.monotonic() - started, called, None


def reason(exc):
    from langchain_core import exceptions as errors
    status = getattr(exc, 'status_code', None)
    if status is None:  # Gemini errors have a class but no status
        classes = {errors.ModelAuthenticationError: 401, errors.ModelPermissionDeniedError: 403,
                   errors.ModelNotFoundError: 404, errors.ModelRateLimitError: 429}
        status = next((code for kind, code in classes.items() if isinstance(exc, kind)), None)
        if 'API key not valid' in str(exc):
            status = 401
    return {401: 'the key is wrong', 402: 'not enough credits', 403: 'access denied',
            404: 'this model does not exist or has no tool support', 429: 'busy or rate limit',
            }.get(status, 'no answer') + (f' (HTTP {status})' if status else f' ({type(exc).__name__})')


def check_llm(model=None):
    """Does the model answer, how fast, and does it call tools? Costs one request."""
    model = model or os.getenv('MODEL_NAME', '').strip()
    if not model:
        raise SystemExit('Set MODEL_NAME in .env.')
    print('Model:', model, '- waiting up to 60 seconds...', flush=True)
    seconds, called, error = probe(model)
    if error:
        print(f'FAILED after {seconds:.0f}s: {reason(error)}.')
        if '429' in reason(error):
            print(explain_rate_limit(error, model))
        return
    print(f'OK in {seconds:.0f}s, tool call:', 'yes' if called else 'NO, choose another model')
    if model.endswith(':free'):
        print(explain_rate_limit(model=model))


def find_model(count=8):
    """Try free models that declare tool support, one request each, and show which ones work now."""
    import time
    import httpx
    from .llm import OPENROUTER
    try:
        models = httpx.get(OPENROUTER + '/models', timeout=30).raise_for_status().json()['data']
    except Exception:
        raise SystemExit('Could not load the model catalog from OpenRouter.') from None
    names = [m['id'] for m in models
             if m['id'].endswith(':free') and 'tools' in (m.get('supported_parameters') or [])]
    print(f'{len(names)} free models with tools. Trying {min(count, len(names))}, up to 40 seconds each.')
    working = []
    for name in names[:count]:
        print(f'  {name:55} ', end='', flush=True)
        seconds, called, error = probe(name, timeout=40)
        print(reason(error) if error else f'OK {seconds:.0f}s, tool call: {"yes" if called else "no"}', flush=True)
        if getattr(error, 'status_code', None) == 401:
            return
        if called:
            working.append((seconds, name))
        time.sleep(3)  # stay under 20 requests a minute
    if working:
        print('\nThese work now, the fastest first. Put one into MODEL_NAME in .env:')
        for seconds, name in sorted(working):
            print(f'  {name}')
    else:
        print('\nNone of them works now. Try again later.')
    print(explain_rate_limit(model=names[0] if names else None))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--online', action='store_true', help='Check public OpenRouter model catalog and YouTube oEmbed')
    parser.add_argument('--llm', action='store_true', help='Send one small tool request to MODEL_NAME and show the time')
    parser.add_argument('--model', help='With --llm: test this model instead of MODEL_NAME')
    parser.add_argument('--find', action='store_true', help='Try up to 8 free OpenRouter models, one request each')
    args = parser.parse_args()
    if args.llm or args.find:
        from dotenv import load_dotenv
        from .storage import ROOT
        load_dotenv(ROOT / '.env')
        try:
            find_model() if args.find else check_llm(args.model)
        except ValueError as exc:  # a missing key
            raise SystemExit(str(exc)) from None
        return
    print('Python:', sys.version.split()[0], '(recommended: 3.11 or 3.12)')
    for module in ['langgraph', 'langchain_openai', 'telegram', 'PIL', 'pymupdf', 'pdf2docx', 'img2pdf', 'cv2', 'rembg', 'whisper', 'yt_dlp']:
        print(module + ':', 'available' if importlib.util.find_spec(module) else 'MISSING')
    for exe in ['ffmpeg', 'ffprobe', 'deno']:
        print(exe + ':', 'available' if shutil.which(exe) else 'MISSING')
    print('LibreOffice:', 'available' if find_soffice() else 'MISSING')
    if args.online:
        import httpx
        from dotenv import load_dotenv
        from .config import ROOT
        load_dotenv(ROOT / '.env')
        try:
            r = httpx.get('https://openrouter.ai/api/v1/models', timeout=30)
            r.raise_for_status()
            models = r.json()['data']
            name = os.getenv('MODEL_NAME', '')
            match = next((m for m in models if m['id'] == name), None)
            print('Configured model supports tools:', bool(match and 'tools' in match.get('supported_parameters', [])))
            print('Examples of tool-capable free models (availability can change):')
            for m in [m for m in models if m['id'].endswith(':free') and 'tools' in m.get('supported_parameters', [])][:8]:
                print(' ', m['id'])
            response = httpx.get('https://www.youtube.com/oembed', params={'url': 'https://www.youtube.com/watch?v=jNQXAC9IVRw', 'format': 'json'}, timeout=20)
            print('YouTube oEmbed HTTP:', response.status_code)
        except Exception:
            print('Online check failed; no secrets or raw network errors displayed.')

if __name__ == '__main__':
    main()
