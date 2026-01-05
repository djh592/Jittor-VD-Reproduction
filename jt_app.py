################################################################################
# Lightweight Gradio app that mirrors `app.py` UI but calls the jittor
# pipeline scripts (`jt_*.py`) via subprocess. This keeps the UI same as the
# original demo while reusing the jittor implementations without heavy refactor.
################################################################################

import os
import sys
import uuid
import glob
import subprocess
import socket
from pathlib import Path

_REPO_ROOT = Path(__file__).parent
_DEFAULT_GRADIO_TEMP = _REPO_ROOT / "outputs" / "gradio_tmp"
os.environ.setdefault("GRADIO_TEMP_DIR", str(_DEFAULT_GRADIO_TEMP))
try:
    os.makedirs(os.environ["GRADIO_TEMP_DIR"], exist_ok=True)
except Exception:
    # If repo is read-only, fall back to user cache.
    fallback = Path.home() / ".cache" / "gradio_tmp"
    os.environ["GRADIO_TEMP_DIR"] = str(fallback)
    os.makedirs(os.environ["GRADIO_TEMP_DIR"], exist_ok=True)

from PIL import Image
import gradio as gr

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except Exception:
        return default


# Defaults for interactive demo.
# NOTE: VD uses CFG which effectively doubles batch internally.
n_sample_image = _env_int("JT_N_SAMPLE_IMAGE", 1)
n_sample_text = _env_int("JT_N_SAMPLE_TEXT", 4)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)).strip())
    except Exception:
        return float(default)

jt_image_size = _env_int("JT_IMAGE_SIZE", 512)


def _base_env() -> dict:
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    return env


def _ensure_dir(p):
    os.makedirs(os.path.dirname(p) or '.', exist_ok=True)


def _save_pil(im, path):
    _ensure_dir(path)
    im.save(path)


def _normalize_gradio_image(x):
    """Normalize gr.Image input across tool modes.

    Gradio may pass:
    - PIL.Image.Image (type='pil')
    - dict with keys like {'image': <pil/np/str>, 'mask': ...}
    - numpy array
    - path/URL string
    """
    if x is None:
        return None
    if isinstance(x, Image.Image):
        return x
    if isinstance(x, dict):
        x = x.get('image', None)
        if x is None:
            return None
    if isinstance(x, Image.Image):
        return x
    try:
        import numpy as np

        if isinstance(x, np.ndarray):
            return Image.fromarray(x.astype('uint8'))
    except Exception:
        pass
    if isinstance(x, (str, Path)):
        return Image.open(str(x)).convert('RGB')
    raise TypeError(f"Unsupported image input type: {type(x)}")


class JTRunner:
    def __init__(self, use_cuda: bool = True):
        self.py = sys.executable
        self.use_cuda = use_cuda
        self.root = _REPO_ROOT
        # Default: torch side (CLIP/VAE/Optimus) uses CUDA as well.
        # Override via: JT_TORCH_DEVICE=cpu
        self.torch_device = os.environ.get("JT_TORCH_DEVICE", "cuda").strip() or "cuda"

    @staticmethod
    def _tail(s: str, max_chars: int = 4000) -> str:
        if not s:
            return ""
        s = str(s)
        return s[-max_chars:]

    def _run(self, script: str, args: list):
        cmd = [self.py, str(self.root / script)] + args
        if self.use_cuda:
            cmd.append('--use-cuda')
        # Capture output so we can show a useful error in the UI.
        # Still echo logs to the terminal for debugging.
        # Mirror tools/run_jt_app_examples.py: fixed cwd at repo root and a base env.
        p = subprocess.run(
            cmd,
            cwd=str(self.root),
            env=_base_env(),
            text=True,
            capture_output=True,
        )
        if p.stdout:
            sys.stdout.write(p.stdout)
            sys.stdout.flush()
        if p.stderr:
            sys.stderr.write(p.stderr)
            sys.stderr.flush()
        if p.returncode != 0:
            raise RuntimeError(
                "Subprocess failed.\n"
                f"Command: {cmd}\n"
                f"STDERR (tail):\n{self._tail(p.stderr)}"
            )

    def _glob_outputs(self, out_base):
        base = str(out_base)
        root, ext = os.path.splitext(base)
        if ext == '':
            ext = '.png'
            base = root + ext
        # if multiple samples created, scripts append _0/_1 etc.
        matches = sorted(glob.glob(f"{root}_*{ext}"))
        if not matches and os.path.exists(base):
            matches = [base]
        return matches

    def inference_t2i(self, text, seed):
        uid = uuid.uuid4().hex
        out_base = f"outputs/jt_app_examples/t2i/jt_t2i_{uid}.png"
        _ensure_dir(out_base)
        args = [
            '--prompt', str(text or ''),
            '--size', str(int(jt_image_size)),
            '--seed', str(int(seed or 0)),
            '--n-samples', str(n_sample_image),
            '--out', out_base,
            '--torch-device', str(self.torch_device),
        ]
        self._run('jt_t2i.py', args)
        paths = self._glob_outputs(out_base)
        imgs = [Image.open(p).convert('RGB') for p in paths]
        return imgs

    def inference_i2i(self, im, fid_lvl, fcs_lvl, clr_adj, seed):
        im = _normalize_gradio_image(im)
        uid = uuid.uuid4().hex
        tmp_in = f"/tmp/jt_i2i_in_{uid}.png"
        _save_pil(im, tmp_in)
        out_base = f"outputs/jt_app_examples/i2i/jt_i2i_{uid}.png"
        args = [
            '--image', tmp_in,
            '--size', str(int(jt_image_size)),
            '--fid-lvl', str(float(fid_lvl or 0)),
            '--fcs-lvl', str(float(fcs_lvl or 0.5)),
            '--clr-adj', str(clr_adj or 'Simple'),
            '--seed', str(int(seed or 0)),
            '--n-samples', str(n_sample_image),
            '--out', out_base,
            '--torch-device', str(self.torch_device),
        ]
        self._run('jt_i2i.py', args)
        paths = self._glob_outputs(out_base)
        imgs = [Image.open(p).convert('RGB') for p in paths]
        return imgs

    def inference_i2t(self, im, seed):
        im = _normalize_gradio_image(im)
        uid = uuid.uuid4().hex
        tmp_in = f"/tmp/jt_i2t_in_{uid}.png"
        _save_pil(im, tmp_in)
        out_base = f"outputs/jt_app_examples/i2t/jt_i2t_{uid}.txt"
        args = [
            '--image', tmp_in,
            '--size', str(int(jt_image_size)),
            '--seed', str(int(seed or 0)),
            '--n-samples', str(n_sample_text),
            '--temperature', str(_env_float("JT_TEMPERATURE", 1.0)),
            '--out', out_base,
            '--torch-device', str(self.torch_device),
        ]
        self._run('jt_i2t.py', args)
        # read produced text file
        if os.path.exists(out_base):
            with open(out_base, 'r', encoding='utf-8') as f:
                return f.read()
        return ''

    def inference_t2t(self, text, seed):
        uid = uuid.uuid4().hex
        out_base = f"outputs/jt_app_examples/t2t/jt_t2t_{uid}.txt"
        args = [
            '--text', str(text or ''),
            '--seed', str(int(seed or 0)),
            '--n-samples', str(n_sample_text),
            '--temperature', str(_env_float("JT_TEMPERATURE", 1.0)),
            '--out', out_base,
            '--torch-device', str(self.torch_device),
        ]
        self._run('jt_t2t.py', args)
        if os.path.exists(out_base):
            with open(out_base, 'r', encoding='utf-8') as f:
                return f.read()
        return ''

    def inference_dcg(self, imctx, fcs_lvl, textctx, textstrength, seed):
        # imctx is a PIL image in the Gradio UI
        imctx = _normalize_gradio_image(imctx)
        uid = uuid.uuid4().hex
        tmp_in = f"/tmp/jt_dcg_in_{uid}.png"
        _save_pil(imctx, tmp_in)
        out_base = f"outputs/jt_app_examples/dcg/jt_dcg_{uid}.png"
        args = [
            '--image', tmp_in,
            '--prompt', str(textctx or ''),
            '--textstrength', str(float(textstrength or 0)),
            '--fcs-lvl', str(int(float(fcs_lvl or 0))),
            '--height', str(int(jt_image_size)),
            '--width', str(int(jt_image_size)),
            '--seed', str(int(seed or 0)),
            '--n-samples', str(n_sample_image),
            '--out', out_base,
            '--torch-device', str(self.torch_device),
        ]
        self._run('jt_dcg.py', args)
        paths = self._glob_outputs(out_base)
        imgs = [Image.open(p).convert('RGB') for p in paths]
        return imgs

    def inference_tcg(self, *args):
        # args expected as in app.py: [img0, imgm0, istr0, fcs0, msk0, img1, imgm1, istr1, fcs1, msk1, text, tstrength, seed]
        uid = uuid.uuid4().hex
        # extract images and params
        img0 = _normalize_gradio_image(args[0])
        img1 = _normalize_gradio_image(args[5])
        istr0 = args[2] if len(args) > 2 else 1.0
        istr1 = args[7] if len(args) > 7 else 1.0
        fcs0 = args[3] if len(args) > 3 else 0
        fcs1 = args[8] if len(args) > 8 else 0
        text = args[10] if len(args) > 10 else ''
        tstrength = args[11] if len(args) > 11 else 0
        seed = args[12] if len(args) > 12 else 0

        tmp0 = f"/tmp/jt_tcg_i0_{uid}.png"
        tmp1 = f"/tmp/jt_tcg_i1_{uid}.png"
        _save_pil(img0, tmp0)
        _save_pil(img1, tmp1)

        out_base = f"outputs/jt_app_examples/tcg/jt_tcg_{uid}.png"
        args_cmd = [
            '--image0', tmp0,
            '--image1', tmp1,
            '--weight0', str(float(istr0 or 1.0)),
            '--weight1', str(float(istr1 or 1.0)),
            '--fcs0', str(int(float(fcs0 or 0))),
            '--fcs1', str(int(float(fcs1 or 0))),
            '--prompt', str(text or ''),
            '--textstrength', str(float(tstrength or 0)),
            '--height', str(int(jt_image_size)),
            '--width', str(int(jt_image_size)),
            '--seed', str(int(seed or 0)),
            '--n-samples', str(n_sample_image),
            '--out', out_base,
            '--torch-device', str(self.torch_device),
        ]
        self._run('jt_tcg.py', args_cmd)
        paths = self._glob_outputs(out_base)
        imgs = [Image.open(p).convert('RGB') for p in paths]
        # return input gallery (two images) and output gallery
        return [Image.open(tmp0).convert('RGB'), Image.open(tmp1).convert('RGB')], imgs

    def inference_mcg(self, *args):
        # args expected as in app.py: 4 image blocks then text, tstrength, seed
        uid = uuid.uuid4().hex
        # extract 4 images, weights and fcs
        imgs_in = []
        weights = []
        fcs = []
        for i in range(4):
            base = i * 5
            img = args[base] if len(args) > base else None
            if img is not None:
                img = _normalize_gradio_image(img)
            weight = args[base + 2] if len(args) > base + 2 else 1.0
            fcs_i = args[base + 3] if len(args) > base + 3 else 0
            if img is not None:
                tmp = f"/tmp/jt_mcg_i{i}_{uid}.png"
                _save_pil(img, tmp)
                imgs_in.append(tmp)
            else:
                imgs_in.append('')
            weights.append(float(weight or 0))
            fcs.append(int(float(fcs_i or 0)))

        text = args[20] if len(args) > 20 else ''
        tstrength = args[21] if len(args) > 21 else 0
        seed = args[22] if len(args) > 22 else 0

        out_base = f"outputs/jt_app_examples/mcg/jt_mcg_{uid}.png"
        cmd_args = [
            '--image0', imgs_in[0] or '', '--weight0', str(weights[0]), '--fcs0', str(fcs[0]),
            '--image1', imgs_in[1] or '', '--weight1', str(weights[1]), '--fcs1', str(fcs[1]),
            '--image2', imgs_in[2] or '', '--weight2', str(weights[2]), '--fcs2', str(fcs[2]),
            '--image3', imgs_in[3] or '', '--weight3', str(weights[3]), '--fcs3', str(fcs[3]),
            '--prompt', str(text or ''),
            '--textstrength', str(float(tstrength or 0)),
            '--height', str(int(jt_image_size)),
            '--width', str(int(jt_image_size)),
            '--seed', str(int(seed or 0)),
            '--n-samples', str(n_sample_image),
            '--out', out_base,
            '--torch-device', str(self.torch_device),
        ]
        self._run('jt_mcg.py', cmd_args)
        paths = self._glob_outputs(out_base)
        imgs = [Image.open(p).convert('RGB') for p in paths]
        # return input gallery and output gallery
        input_imgs = [Image.open(p).convert('RGB') for p in imgs_in if p]
        return input_imgs, imgs


# Default CUDA on (no need to set JT_USE_CUDA=1).
runner = JTRunner(use_cuda=os.environ.get('JT_USE_CUDA', '1') != '0')


css = """
    #customized_imbox {
        min-height: 450px;
    }
"""


def _build_demo():
    # A simple, robust UI to showcase all implemented jt_* features.
    # Avoids dynamic component updates (which can lead to 422 if mismatched) and
    # avoids share=True (which injects iframe-resizer from cdnjs and is often blocked).

    def _as_gradio_error(e: Exception) -> "gr.Error":
        msg = str(e)
        # Common Jittor OOM signature.
        if "Unable to alloc cuda device memory" in msg or "cuda_device_allocator" in msg:
            msg = (
                "CUDA OOM while running a JT pipeline.\n\n"
                "Tips:\n"
                "- Close other GPU jobs (check `nvidia-smi`).\n"
                "- Keep JT_N_SAMPLE_IMAGE=1 (default).\n"
                "- Reduce resolution: set JT_IMAGE_SIZE=256 (default) or smaller (e.g. 192).\n"
                "- If you still need to, move torch side off-GPU with JT_TORCH_DEVICE=cpu.\n\n"
                f"Details:\n{msg}"
            )
        return gr.Error(msg)

    def ui_t2i(prompt, seed):
        try:
            return runner.inference_t2i(prompt, seed)
        except Exception as e:
            raise _as_gradio_error(e)

    def ui_i2i(image, fidelity, focus, color_adjust, seed):
        try:
            return runner.inference_i2i(image, fidelity, focus, color_adjust, seed)
        except Exception as e:
            raise _as_gradio_error(e)

    def ui_i2t(image, seed):
        try:
            return runner.inference_i2t(image, seed)
        except Exception as e:
            raise _as_gradio_error(e)

    def ui_t2t(text, seed):
        try:
            return runner.inference_t2t(text, seed)
        except Exception as e:
            raise _as_gradio_error(e)

    def ui_dcg(image, focus, text, text_domination, seed):
        try:
            return runner.inference_dcg(image, focus, text, text_domination, seed)
        except Exception as e:
            raise _as_gradio_error(e)

    def ui_tcg(img0, weight0, fcs0, img1, weight1, fcs1, prompt, textstrength, seed):
        try:
            # Map to runner signature: [img0, imgm0, istr0, fcs0, msk0, img1, imgm1, istr1, fcs1, msk1, text, tstrength, seed]
            return runner.inference_tcg(
                img0, None, weight0, fcs0, False,
                img1, None, weight1, fcs1, False,
                prompt, textstrength, seed,
            )
        except Exception as e:
            raise _as_gradio_error(e)

    def ui_mcg(
        img0, weight0, fcs0,
        img1, weight1, fcs1,
        img2, weight2, fcs2,
        img3, weight3, fcs3,
        prompt, textstrength, seed,
    ):
        try:
            # Map to runner signature: 4 image blocks then text, tstrength, seed.
            # Each image block: [img, imgm, weight, fcs, msk]
            return runner.inference_mcg(
                img0, None, weight0, fcs0, False,
                img1, None, weight1, fcs1, False,
                img2, None, weight2, fcs2, False,
                img3, None, weight3, fcs3, False,
                prompt, textstrength, seed,
            )
        except Exception as e:
            raise _as_gradio_error(e)

    t2i = gr.Interface(
        fn=ui_t2i,
        inputs=[
            gr.Textbox(lines=4, label="Prompt"),
            gr.Number(value=20, label="Seed", precision=0),
        ],
        outputs=[gr.Gallery(label="Images")],
        allow_flagging="never",
        api_name=None,
        title="Jittor Versatile Diffusion (JT demo)",
        description="Calls jt_*.py scripts via subprocess.",
    )

    i2i = gr.Interface(
        fn=ui_i2i,
        inputs=[
            gr.Image(label="Image", type="pil"),
            gr.Slider(label="Fidelity (0=free, 1=same)", minimum=0, maximum=1, value=0, step=0.02),
            gr.Slider(label="Focus (0=semantic, 1=style)", minimum=0, maximum=1, value=0.5, step=0.02),
            gr.Radio(label="Color Adjustment", choices=["None", "Simple"], value="Simple"),
            gr.Number(value=20, label="Seed", precision=0),
        ],
        outputs=[gr.Gallery(label="Images")],
        allow_flagging="never",
        api_name=None,
    )

    i2t = gr.Interface(
        fn=ui_i2t,
        inputs=[
            gr.Image(label="Image", type="pil"),
            gr.Number(value=20, label="Seed", precision=0),
        ],
        outputs=[gr.Textbox(lines=8, label="Text")],
        allow_flagging="never",
        api_name=None,
    )

    t2t = gr.Interface(
        fn=ui_t2t,
        inputs=[
            gr.Textbox(lines=4, label="Text"),
            gr.Number(value=20, label="Seed", precision=0),
        ],
        outputs=[gr.Textbox(lines=8, label="Text")],
        allow_flagging="never",
        api_name=None,
    )

    dcg = gr.Interface(
        fn=ui_dcg,
        inputs=[
            gr.Image(label="Image", type="pil"),
            gr.Slider(label="Focus (0=semantic, 1=style)", minimum=0, maximum=1, value=0.5, step=0.02),
            gr.Textbox(lines=2, label="Prompt"),
            gr.Slider(label="Text Domination", minimum=0, maximum=1, value=0, step=0.02),
            gr.Number(value=20, label="Seed", precision=0),
        ],
        outputs=[gr.Gallery(label="Images")],
        allow_flagging="never",
        api_name=None,
    )

    tcg = gr.Interface(
        fn=ui_tcg,
        inputs=[
            gr.Image(label="Image 0", type="pil"),
            gr.Slider(label="Weight 0", minimum=0, maximum=1, value=1, step=0.02),
            gr.Slider(label="Focus 0", minimum=0, maximum=1, value=0.5, step=0.02),
            gr.Image(label="Image 1", type="pil"),
            gr.Slider(label="Weight 1", minimum=0, maximum=1, value=1, step=0.02),
            gr.Slider(label="Focus 1", minimum=0, maximum=1, value=0.5, step=0.02),
            gr.Textbox(lines=2, label="Prompt"),
            gr.Slider(label="Text Domination", minimum=0, maximum=1, value=0, step=0.02),
            gr.Number(value=20, label="Seed", precision=0),
        ],
        outputs=[
            gr.Gallery(label="Inputs"),
            gr.Gallery(label="Outputs"),
        ],
        allow_flagging="never",
        api_name=None,
    )

    mcg = gr.Interface(
        fn=ui_mcg,
        inputs=[
            gr.Image(label="Image 0", type="pil"),
            gr.Slider(label="Weight 0", minimum=0, maximum=1, value=1, step=0.02),
            gr.Slider(label="Focus 0", minimum=0, maximum=1, value=0.5, step=0.02),
            gr.Image(label="Image 1", type="pil"),
            gr.Slider(label="Weight 1", minimum=0, maximum=1, value=1, step=0.02),
            gr.Slider(label="Focus 1", minimum=0, maximum=1, value=0.5, step=0.02),
            gr.Image(label="Image 2", type="pil"),
            gr.Slider(label="Weight 2", minimum=0, maximum=1, value=1, step=0.02),
            gr.Slider(label="Focus 2", minimum=0, maximum=1, value=0.5, step=0.02),
            gr.Image(label="Image 3", type="pil"),
            gr.Slider(label="Weight 3", minimum=0, maximum=1, value=1, step=0.02),
            gr.Slider(label="Focus 3", minimum=0, maximum=1, value=0.5, step=0.02),
            gr.Textbox(lines=2, label="Prompt"),
            gr.Slider(label="Text Domination", minimum=0, maximum=1, value=0, step=0.02),
            gr.Number(value=20, label="Seed", precision=0),
        ],
        outputs=[
            gr.Gallery(label="Inputs"),
            gr.Gallery(label="Outputs"),
        ],
        allow_flagging="never",
        api_name=None,
    )

    return gr.TabbedInterface(
        [t2i, i2i, i2t, t2t, dcg, tcg, mcg],
        [
            "Text-to-Image",
            "Image-Variation",
            "Image-to-Text",
            "Text-Variation",
            "Dual-Context Image-Generation",
            "Triple-Context Image-Blender",
            "Multi-Context Image-Blender",
        ],
        css=css,
    )


if __name__ == '__main__':
    demo = _build_demo()

    def _pick_free_port() -> int:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
        s.close()
        return port

    env_port = os.environ.get("JT_APP_PORT", "7861").strip()
    try:
        requested_port = int(env_port)
    except ValueError:
        requested_port = 7861

    port = _pick_free_port() if requested_port == 0 else requested_port
    try:
        demo.launch(server_name="127.0.0.1", server_port=port, share=False)
    except OSError as e:
        fallback = _pick_free_port()
        print(f"[jt_app] Port {port} unavailable ({e}). Falling back to {fallback}.")
        demo.launch(server_name="127.0.0.1", server_port=fallback, share=False)
