"""Real converter smoke tests, skipped when their dependencies are absent."""
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from fileai.storage import Workspace
from fileai.tools import build_tools


def toolset(tmp_path):
    ws = Workspace(tmp_path / 'files')
    llm = FakeMessagesListChatModel(responses=[AIMessage(content='summary')])
    return ws, {t.name:t for t in build_tools(ws,llm)}


def test_docx_to_pdf_real(tmp_path):
    if not (shutil.which('soffice') or Path('/Applications/LibreOffice.app/Contents/MacOS/soffice').exists()):
        pytest.skip('LibreOffice missing')
    from docx import Document
    import pymupdf
    ws, tools = toolset(tmp_path)
    p=ws.allocate('.docx')
    doc=Document(); doc.add_paragraph('FileAI conversion smoke test.'); doc.save(p)
    result=json.loads(tools['docx_to_pdf'].invoke({'file_id':p.name}))
    assert result['ok'], result
    with pymupdf.open(ws.get(result['result']['file_id'])) as pdf:
        assert 'FileAI' in pdf[0].get_text()


def test_pdf_to_docx_real(tmp_path):
    if not importlib.util.find_spec('pdf2docx'):
        pytest.skip('pdf2docx missing')
    import pymupdf
    from docx import Document
    ws, tools=toolset(tmp_path)
    p=ws.allocate('.pdf')
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72,72),'FileAI editable text.')
        pdf.save(p)
    result=json.loads(tools['pdf_to_docx'].invoke({'file_id':p.name}))
    assert result['ok'],result
    assert 'FileAI' in '\n'.join(x.text for x in Document(ws.get(result['result']['file_id'])).paragraphs)


def test_image_inpainting_real(tmp_path):
    if not importlib.util.find_spec('cv2'):
        pytest.skip('OpenCV missing')
    from PIL import Image
    ws, tools=toolset(tmp_path)
    p=ws.allocate('.png'); Image.new('RGB',(80,80),'blue').save(p)
    result=json.loads(tools['remove_image_watermark'].invoke(dict(file_id=p.name,x=10,y=10,width=10,height=10)))
    assert result['ok'],result
    assert Image.open(ws.get(result['result']['file_id'])).size == (80,80)


def test_ffmpeg_real(tmp_path):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('FFmpeg/ffprobe missing')
    ws,tools=toolset(tmp_path)
    p=ws.allocate('.mp4')
    subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-f','lavfi','-i','color=c=blue:s=160x120:d=2','-f','lavfi','-i','sine=frequency=440:duration=2','-c:v','libx264','-c:a','aac','-shortest',str(p)],check=True,timeout=30)
    for name in ('compress_video','extract_audio'):
        result=json.loads(tools[name].invoke({'file_id':p.name}))
        assert result['ok'],result


def test_video_watermark_real(tmp_path):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe') or not importlib.util.find_spec('cv2'):
        pytest.skip('FFmpeg/ffprobe/OpenCV missing')
    ws, tools = toolset(tmp_path)
    p = ws.allocate('.mp4')
    subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-f','lavfi','-i','testsrc=size=160x120:duration=1','-c:v','libx264','-pix_fmt','yuv420p',str(p)], check=True, timeout=30)
    result = json.loads(tools['remove_video_watermark'].invoke(dict(file_id=p.name, x=10, y=10, width=20, height=20)))
    assert result['ok'], result


@pytest.mark.parametrize('video', [False, True])
def test_auto_watermark_removal(tmp_path, video):
    import cv2
    import numpy as np
    ws, tools = toolset(tmp_path)
    frame = np.full((240, 400, 3), 80, np.uint8)
    cv2.putText(frame, 'DEMO', (298, 223), cv2.FONT_HERSHEY_SIMPLEX, .9, (230,)*3, 2)
    p = ws.allocate('.mp4' if video else '.png')
    if video:
        writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*'mp4v'), 10, (400, 240))
        for _ in range(12):
            writer.write(frame)
        writer.release()
    else:
        cv2.imwrite(str(p), frame)
    tool = tools['remove_video_watermark' if video else 'remove_image_watermark']
    result = json.loads(tool.invoke({'file_id': p.name}))
    assert result['ok'], result
    path = str(ws.get(result['result']['file_id']))
    if video:
        cap = cv2.VideoCapture(path)
        ok, output = cap.read()
        cap.release()
        assert ok
    else:
        output = cv2.imread(path)
    assert output[195:230, 290:390].max() < 110


def test_no_watermark(tmp_path):
    from PIL import Image
    ws, tools = toolset(tmp_path)
    path = ws.allocate('.png')
    Image.new('RGB', (320, 240), 'blue').save(path)
    result = json.loads(tools['remove_image_watermark'].invoke({'file_id': path.name}))
    assert not result['ok'] and 'could not be located' in result['error']
    assert not ws.deliveries


def test_translucent_text_preserves_texture():
    import cv2
    import numpy as np
    from fileai.watermarks import detect, remove_text
    rng = np.random.default_rng(5)
    clean = np.clip(110 + rng.normal(0, 8, (240, 480, 3)), 0, 255).astype(np.uint8)
    ink = np.zeros(clean.shape[:2], np.uint8)
    cv2.putText(ink, 'WATERMARK', (42,135), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 3, cv2.LINE_AA)
    alpha = ink[:,:,None] / 255 * .45
    marked = np.round(clean*(1-alpha) + 255*alpha).astype(np.uint8)
    mask = detect(marked).mask
    restored = remove_text(marked)
    old = cv2.inpaint(marked, mask, 3, cv2.INPAINT_TELEA)
    def error(result):
        return np.abs(result.astype(float)-clean)[ink > 180].mean()
    assert error(restored) < error(old) * .85
    assert np.array_equal(restored[mask == 0], marked[mask == 0])


@pytest.mark.parametrize('origin, ink, angle', [
    ((90, 108), 45, 0),
    ((100, 140), 200, 30),
    ((80, 185), 148, 0),
    ((24, 44), 55, 0),
])
def test_auto_mask_anywhere_keeps_transparency(tmp_path, origin, ink, angle):
    import cv2
    import numpy as np

    ws, tools = toolset(tmp_path)
    clean = np.full((240, 480, 4), 110, np.uint8)
    clean[:, :, 3] = np.linspace(85, 255, 480, dtype=np.uint8)
    text = np.zeros(clean.shape[:2], np.uint8)
    cv2.putText(text, 'SAMPLE', origin, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 2, cv2.LINE_AA)
    if angle:
        rotation = cv2.getRotationMatrix2D((240, 120), angle, 1)
        text = cv2.warpAffine(text, rotation, (480, 240))
    marked = clean.copy()
    marked[:, :, :3] = 110 + (ink - 110) * (text[:, :, None] / 255.)
    source = ws.allocate('.png')
    cv2.imwrite(str(source), marked)
    result = json.loads(tools['remove_image_watermark'].invoke({'file_id': source.name}))
    assert result['ok'], result
    restored = cv2.imread(str(ws.get(result['result']['file_id'])), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(restored[:, :, 3], clean[:, :, 3])
    assert cv2.absdiff(restored, clean)[text > 90, :3].mean() < 5
    assert np.array_equal(cv2.imread(str(source), cv2.IMREAD_UNCHANGED), marked)


def test_fixed_video_text_with_one_missing_sample(tmp_path):
    import cv2
    import numpy as np

    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('FFmpeg unavailable')
    ws, tools = toolset(tmp_path)
    path = ws.allocate('.mp4')
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (480, 240))
    try:
        for i in range(13):
            frame = np.full((240, 480, 3), 190, np.uint8)
            cv2.circle(frame, (25 + i*20, 190), 16, (25, 130, 120), -1)
            if i != 6:
                cv2.putText(frame, 'SAMPLE', (100, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (32,)*3, 2)
            writer.write(frame)
    finally:
        writer.release()
    result = json.loads(tools['remove_video_watermark'].invoke({'file_id': path.name}))
    assert result['ok'], result
    cap = cv2.VideoCapture(str(ws.get(result['result']['file_id'])))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 13
        ok, frame = cap.read()
        assert ok and frame[85:125, 95:265].min() > 135
        assert frame[190, 25, 0] < 60
    finally:
        cap.release()


@pytest.mark.parametrize('dark', [False, True])
def test_compressed_overlay_removes_glyph_rims(dark):
    """JPEG color bleed around thick lettering should not leave legible outlines."""
    import cv2
    import numpy as np
    from fileai.watermarks import remove_text

    y, x = np.indices((320, 720))
    wave = 9*np.sin(x*.063+y*.033) + 6*np.cos(y*.11) + 4*np.cos(x*.068-y*.16)
    clean = np.stack([140+wave, 110+wave, 30+wave], axis=2).astype(np.uint8)
    ink = np.zeros(clean.shape[:2], np.uint8)
    cv2.putText(ink, 'WATERMARK', (45, 180), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, 9, cv2.LINE_AA)
    alpha = ink[:, :, None] / 255 * .6
    marked = np.round(clean*(1-alpha) + 255*alpha).astype(np.uint8)
    if dark:
        clean, marked = 255-clean, 255-marked
    ok, encoded = cv2.imencode('.jpg', marked, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok
    source = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    restored = remove_text(source)
    error = cv2.absdiff(clean, restored).mean(axis=2)
    rim = cv2.morphologyEx(ink, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 100
    assert np.percentile(error[rim], 95) < 15
    assert error[ink > 128].mean() < 9
    assert np.array_equal(restored[:75], source[:75])
