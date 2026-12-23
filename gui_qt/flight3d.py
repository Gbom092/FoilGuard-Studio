"""Vista 3D animada do voo simulado (PySide6).

O OpenGL desenha num buffer fora da tela e os instrumentos entram por cima com
o ``QPainter``: a tela, a imagem salva e o vídeo exportado saem do mesmo
desenho. Usa só o OpenGL do próprio Qt. Sem OpenGL 3.3 (acesso remoto, driver
antigo) a vista continua funcionando por software, mais simples.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QMatrix4x4, QOffscreenSurface,
                           QOpenGLContext, QPainter, QPainterPath, QPen, QPolygonF, QSurfaceFormat, QVector3D)
from gui_qt.icons import icon
from gui_qt.widgets import ComboBox
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMessageBox,
                               QProgressDialog, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from aircraft.flight_show import RATE, FlightShow, control_words
from aircraft.scene3d import (N_LOAD, Batch, Effects, build_parts, hinge_matrix, look_at, model_matrix, part_deflection, perspective,
                              strip_state)

#: Capítulos com pista.
GROUND = ("decolagem", "pouso")
#: Cor dos ícones do tocador: lê bem no tema claro e no escuro. (Símbolos como
#: ⏮ viram emoji no Windows.)
ICON = "#2F8FD8"
SKY = (0.045, 0.085, 0.150)
LAYERS = (("cg", "CG e ponto neutro", True), ("load", "Carga e estol na asa", True), ("wool", "Tufos de lã", True),
          ("wake", "Esteira da asa", True), ("prop", "Jato da hélice", True), ("forces", "Forças", False),
          ("data", "Dados", True), ("charts", "Gráficos", True))
CAMERAS = {"auto": "automática", "lado": "de lado", "tras": "por trás", "34": "três quartos", "cima": "por cima",
           "cauda": "empenagem", "asa": "asa", "frente": "de frente", "livre": "livre (arraste)"}
#: azimute, elevação, distância em envergaduras, alvo (0 = CG, 1 = empenagem, 2 = asa).
VIEWS = {"lado": (90.0, 6.0, 1.05, 0), "tras": (180.0, 12.0, 1.25, 0), "34": (138.0, 20.0, 1.15, 0),
         "estol": (165.0, 32.0, 1.15, 0),
         "cima": (179.0, 78.0, 1.35, 0), "cauda": (112.0, 12.0, 0.62, 1), "asa": (32.0, 34.0, 0.95, 2),
         "frente": (0.0, 10.0, 1.2, 0), "pista": (118.0, 7.0, 1.0, 0), "pouso": (152.0, 9.0, 1.35, 0)}
CHAPTER_VIEW = {"decolagem": "pista", "pouso": "pouso", "rajada": "34", "curto": "lado", "rolamento": "tras", "dutch": "34", "fugoide": "lado",
                "espiral": "tras", "esteiras": "cauda", "progressao": "asa",
                "estol": "estol"}
CHARTS = {"decolagem": (("v", "V [m/s]"), ("theta", "θ [°]"), ("h", "altura do CG [m]")),
          "curto": (("de", "profundor [°]"), ("alpha", "α [°]"), ("n", "fator de carga")),
          "rolamento": (("da", "aileron [°]"), ("phi", "φ [°]"), ("beta", "β [°]")),
          "dutch": (("dr", "leme [°]"), ("beta", "β [°]"), ("phi", "φ [°]")),
          "fugoide": (("h", "altura [m]"), ("v", "V [m/s]"), ("alpha", "α [°]")),
          "espiral": (("phi", "φ [°]"), ("psi", "ψ [°]"), ("beta", "β [°]")),
          "rajada": (("updraft", "rajada vertical [m/s]"), ("wind", "rajada lateral [m/s]"), ("n", "fator de carga"),
                     ("alpha", "α [°]"), ("beta", "β [°]")),
          "pouso": (("h", "altura do CG [m]"), ("v", "V [m/s]"), ("theta", "θ [°]"), ("psi", "ψ [°]")),
          "esteiras": (("alpha", "α [°]"), ("_eps", "downwash ε [°]"), ("_qt", "q na empenagem [%]")),
          "progressao": (("_cl", "CL"), ("_stall", "asa estolada [%]"), ("_roll", "aileron que sobra [%]"),
                         ("_pitch", "profundor que sobra [%]")),
          "estol": (("alpha", "α [°]"), ("phi", "φ [°] (laranja: pedido)"), ("_stall", "asa estolada [%]"), ("_roll", "aileron que sobra [%]"),
                    ("_pitch", "profundor que sobra [%]"))}

_VS = """#version 330 core
layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in float load;
uniform mat4 vp, m; out vec3 N, P; out float L;
void main(){ vec4 w = m*vec4(p,1.0); P = w.xyz; N = mat3(m)*n; L = load; gl_Position = vp*w; }"""
_FS = """#version 330 core
in vec3 N, P; in float L; uniform vec3 eye, base; uniform int useLoad; uniform float shadow; out vec4 o;
vec3 ramp(float x){
  vec3 a = vec3(0.10,0.30,0.66), b = vec3(0.45,0.72,0.95), c = vec3(0.97,0.95,0.86), d = vec3(0.98,0.60,0.12);
  if (x < 0.45) return mix(a, b, x/0.45);
  if (x < 0.75) return mix(b, c, (x-0.45)/0.30);
  return mix(c, d, clamp((x-0.75)/0.25, 0.0, 1.0));
}
void main(){
  if (shadow > 0.0) { o = vec4(0.0, 0.0, 0.0, shadow); return; }
  vec3 n = normalize(N), v = normalize(eye-P); if (dot(n,v) < 0.0) n = -n;
  vec3 l1 = normalize(vec3(-0.35,0.45,0.85)), l2 = normalize(vec3(0.8,-0.6,0.25));
  float d = max(dot(n,l1),0.0), d2 = max(dot(n,l2),0.0);
  float s = pow(max(dot(n,normalize(l1+v)),0.0), 42.0), f = pow(1.0-max(dot(n,v),0.0), 3.0);
  vec3 a = base;
  if (useLoad == 1) {
    float sev = max(L-2.0, 0.0);
    a = ramp(clamp(sev > 0.0 ? 1.0 : L, 0.0, 1.0));
    if (sev > 0.0) {                       // faixa estolada: vermelho listrado, legível sem a cor
      float stripe = smoothstep(0.35, 0.65, abs(fract((P.x+P.y)*26.0)-0.5)*2.0);
      a = mix(a, mix(vec3(0.86,0.10,0.16), vec3(0.30,0.02,0.06), stripe), clamp(sev*1.6, 0.0, 1.0));
    }
  }
  o = vec4(a*(0.30+0.68*d+0.26*d2) + vec3(0.55,0.8,1.0)*f*0.22 + vec3(1.0)*s*0.30, 1.0);
}"""
_VF = """#version 330 core
layout(location=0) in vec3 p; layout(location=1) in vec4 c; uniform mat4 mvp; out vec4 C;
void main(){ C = c; gl_Position = mvp*vec4(p,1.0); }"""
_FF = """#version 330 core
in vec4 C; out vec4 o; void main(){ o = C; }"""
_VG = """#version 330 core
layout(location=0) in vec3 p; uniform mat4 mvp; out vec3 P; void main(){ P = p; gl_Position = mvp*vec4(p,1.0); }"""
_FG = """#version 330 core
in vec3 P; uniform vec3 eye, sky; uniform float runway, cell; out vec4 o;
float grid(vec2 q, float w){ vec2 g = abs(fract(q-0.5)-0.5)/fwidth(q); return 1.0-min(min(g.x,g.y)/w, 1.0); }
void main(){
  float r = length(P.xy-eye.xy), fog = exp(-r/(cell*26.0));
  vec3 c = vec3(0.060,0.105,0.165);
  c += vec3(0.10,0.17,0.26)*grid(P.xy/cell, 1.2) + vec3(0.12,0.22,0.34)*grid(P.xy/(cell*10.0), 1.8);
  if (runway > 0.5) {
    float a = 1.0-smoothstep(1.95,2.0,abs(P.y));
    c = mix(c, vec3(0.120,0.135,0.160), a);
    float dash = step(fract(P.x/4.0),0.5)*(1.0-smoothstep(0.045,0.06,abs(P.y)));
    float edge = 1.0-smoothstep(0.03,0.045,abs(abs(P.y)-1.9));
    float tick = (1.0-smoothstep(0.06,0.09,abs(fract(P.x/10.0+0.5)-0.5)*10.0))*step(1.35,abs(P.y));
    c = mix(c, vec3(0.92,0.94,0.98), a*max(dash,max(edge,tick)));
  }
  o = vec4(mix(sky, c, fog), 1.0);
}"""


def _q(m: np.ndarray) -> QMatrix4x4:
    return QMatrix4x4(*[float(v) for v in np.asarray(m).ravel()])


# --------------------------------------------------------------------------- #
class GLRenderer:
    """Desenha num framebuffer com MSAA. Levanta ``RuntimeError`` sem OpenGL 3.3."""

    def __init__(self) -> None:
        from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat,
                                      QOpenGLShader, QOpenGLShaderProgram, QOpenGLVertexArrayObject)

        self._t = (QOpenGLBuffer, QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat, QOpenGLVertexArrayObject)
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        self.ctx = QOpenGLContext()
        self.ctx.setFormat(fmt)
        if not self.ctx.create():
            raise RuntimeError("não foi possível criar um contexto OpenGL")
        got = self.ctx.format()
        if (got.majorVersion(), got.minorVersion()) < (3, 3):
            raise RuntimeError(f"OpenGL {got.majorVersion()}.{got.minorVersion()} (precisa de 3.3)")
        self.surface = QOffscreenSurface()
        self.surface.setFormat(got)
        self.surface.create()
        if not self.ctx.makeCurrent(self.surface):
            raise RuntimeError("contexto OpenGL sem superfície")
        self.gl = self.ctx.functions()
        self.prog = {}
        for name, vs, fs in (("mesh", _VS, _FS), ("flat", _VF, _FF), ("ground", _VG, _FG)):
            p = QOpenGLShaderProgram()
            if not (p.addShaderFromSourceCode(QOpenGLShader.Vertex, vs)
                    and p.addShaderFromSourceCode(QOpenGLShader.Fragment, fs) and p.link()):
                raise RuntimeError("shader: " + p.log())
            self.prog[name] = p
        self.fbo = None
        self.meshes: Dict[str, tuple] = {}
        self.dyn = self._buffer()
        self.dyn_vao = self._vao(self.dyn, self.prog["flat"], ((0, 0, 3), (1, 12, 4)), 28)
        self.floor = self._buffer()
        self.floor_vao = self._vao(self.floor, self.prog["ground"], ((0, 0, 3),), 12)
        self.ctx.doneCurrent()

    def _buffer(self):
        b = self._t[0](self._t[0].Type.VertexBuffer)
        b.create()
        return b

    def _vao(self, buffer, prog, attrs, stride):
        v = self._t[3]()
        v.create()
        v.bind()
        buffer.bind()
        prog.bind()
        for loc, off, size in attrs:
            prog.enableAttributeArray(loc)
            prog.setAttributeBuffer(loc, 0x1406, off, size, stride)
        v.release()
        buffer.release()
        return v

    def upload(self, parts) -> None:
        self.ctx.makeCurrent(self.surface)
        self.meshes = {}
        for i, p in enumerate(parts):
            data = np.hstack([p.pos, p.nrm]).astype("f4").tobytes()
            b = self._buffer()
            b.bind()
            b.allocate(data, len(data))
            lb = self._buffer()
            lb.bind()
            zero = np.zeros(len(p.pos), "f4").tobytes()
            lb.allocate(zero, len(zero))
            v = self._vao(b, self.prog["mesh"], ((0, 0, 3), (1, 12, 3)), 24)
            v.bind()
            lb.bind()
            self.prog["mesh"].enableAttributeArray(2)
            self.prog["mesh"].setAttributeBuffer(2, 0x1406, 0, 1, 4)
            v.release()
            self.meshes[i] = (b, lb, v, len(p.pos))
        self.ctx.doneCurrent()

    def draw(self, size: QSize, scene: "Scene") -> QImage:
        gl = self.gl
        if not self.ctx.makeCurrent(self.surface):
            raise RuntimeError("contexto OpenGL perdido")
        FBO, FMT = self._t[1], self._t[2]
        if self.fbo is None or self.fbo.size() != size:
            f = FMT()
            f.setSamples(4)
            f.setAttachment(FBO.Attachment.CombinedDepthStencil)
            self.fbo = FBO(size, f)
        self.fbo.bind()
        gl.glViewport(0, 0, size.width(), size.height())
        gl.glClearColor(*SKY, 1.0)
        gl.glClear(0x4000 | 0x0100)
        gl.glEnable(0x0B71)
        gl.glDisable(0x0BE2)
        eye = QVector3D(*[float(v) for v in scene.eye])
        # Chão.
        p = self.prog["ground"]
        p.bind()
        x, y = scene.eye[0], scene.eye[1]
        far = 1500.0
        floor = np.array([[x - far, y - far, 0], [x + far, y - far, 0], [x + far, y + far, 0], [x - far, y - far, 0],
                          [x + far, y + far, 0], [x - far, y + far, 0]], "f4").tobytes()
        self.floor.bind()
        self.floor.allocate(floor, len(floor))
        p.setUniformValue(p.uniformLocation("mvp"), _q(scene.vp))
        p.setUniformValue(p.uniformLocation("eye"), eye)
        p.setUniformValue(p.uniformLocation("sky"), QVector3D(*SKY))
        p.setUniformValue1f(p.uniformLocation("runway"), 1.0 if scene.runway else 0.0)
        p.setUniformValue1f(p.uniformLocation("cell"), 1.0 if scene.runway else 10.0)
        self.floor_vao.bind()
        gl.glDrawArrays(4, 0, 6)
        self.floor_vao.release()
        gl.glEnable(0x0BE2)
        gl.glBlendFuncSeparate(0x0302, 0x0303, 1, 0x0303)
        # Aeronave (e a sombra dela).
        p = self.prog["mesh"]
        p.bind()
        p.setUniformValue(p.uniformLocation("eye"), eye)
        for shadow in ((0.30, 0.0) if scene.shadow else (0.0,)):
            p.setUniformValue1f(p.uniformLocation("shadow"), shadow)
            p.setUniformValue(p.uniformLocation("vp"), _q(scene.vp))
            if shadow:
                gl.glEnable(0x0B90)                       # estêncil: a sombra não soma nas sobreposições
                gl.glClear(0x0400)
                gl.glStencilFunc(0x0202, 0, 0xFF)
                gl.glStencilOp(0x1E00, 0x1E00, 0x1E02)
            for i, part in enumerate(scene.parts[:scene.hidden_from]):
                b, lb, vao, count = self.meshes[i]
                m = scene.model @ scene.local[i]
                if shadow:
                    m = scene.flatten @ m
                p.setUniformValue(p.uniformLocation("m"), _q(m))
                p.setUniformValue(p.uniformLocation("base"), QVector3D(*part.color))
                use = part.load is not None and scene.load is not None
                p.setUniformValue1i(p.uniformLocation("useLoad"), 1 if use else 0)
                if use and not shadow:
                    data = scene.vertex_load(i).astype("f4").tobytes()
                    lb.bind()
                    lb.write(0, data, len(data))
                    lb.release()
                vao.bind()
                gl.glDrawArrays(4, 0, count)
                vao.release()
            if shadow:
                gl.glDisable(0x0B90)
        # Efeitos: transparentes, sem escrever profundidade.
        p = self.prog["flat"]
        p.bind()
        gl.glDepthMask(False)
        for batches, m in scene.effects:
            p.setUniformValue(p.uniformLocation("mvp"), _q(scene.vp @ m))
            for b in batches:
                if not len(b.pos):
                    continue
                data = np.hstack([b.pos, b.rgba]).astype("f4").tobytes()
                self.dyn.bind()
                self.dyn.allocate(data, len(data))
                gl.glBlendFuncSeparate(0x0302, 1 if b.additive else 0x0303, 1, 0x0303)
                self.dyn_vao.bind()
                gl.glDrawArrays(4, 0, len(b.pos))
                self.dyn_vao.release()
        gl.glDepthMask(True)
        img = self.fbo.toImage(True)
        self.fbo.release()
        self.ctx.doneCurrent()
        return img.convertToFormat(QImage.Format_RGB32)


class SoftRenderer:
    """Reserva sem OpenGL: triângulos ordenados por profundidade."""

    def upload(self, parts) -> None:
        self.light = np.array([-0.35, 0.45, 0.85]) / 1.03

    def draw(self, size: QSize, scene: "Scene") -> QImage:
        img = QImage(size, QImage.Format_RGB32)
        img.fill(QColor.fromRgbF(*SKY))
        w, h = size.width(), size.height()
        polys, depth, cols = [], [], []

        def push(world: np.ndarray, rgba: np.ndarray):
            clip = np.concatenate([world, np.ones((len(world), 1))], 1) @ scene.vp.T
            tri = clip.reshape(-1, 3, 4)
            ok = np.all(tri[..., 3] > 0.05, axis=1)
            tri = tri[ok]
            ndc = tri[..., :2] / tri[..., 3:4]
            polys.append(np.stack([(ndc[..., 0] + 1) * w / 2, (1 - ndc[..., 1]) * h / 2], 2))
            depth.append(tri[..., 3].mean(1))
            cols.append(rgba[ok])

        # Linhas do chão em volta da aeronave.
        cell = 2.0 if scene.runway else 10.0
        painter = QPainter(img)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(50, 78, 112), 1))
        c = np.round(scene.target[:2] / cell) * cell
        for k in range(-14, 15):
            for a, b in ((np.array([c[0] + k * cell, c[1] - 14 * cell]), np.array([c[0] + k * cell, c[1] + 14 * cell])),
                         (np.array([c[0] - 14 * cell, c[1] + k * cell]), np.array([c[0] + 14 * cell, c[1] + k * cell]))):
                pts = [scene.project(np.array([*(a + (b - a) * u), 0.0]), w, h) for u in np.linspace(0, 1, 9)]
                for p0, p1 in zip(pts, pts[1:]):
                    if p0 and p1:
                        painter.drawLine(QPointF(*p0), QPointF(*p1))
        for i, part in enumerate(scene.parts[:scene.hidden_from]):
            m = scene.model @ scene.local[i]
            pos = part.pos @ m[:3, :3].T + m[:3, 3]
            n = part.nrm[::3] @ m[:3, :3].T
            face = pos.reshape(-1, 3, 3).mean(1)
            view = scene.eye - face
            n = np.where(np.sum(n * view, 1)[:, None] < 0, -n, n)
            shade = 0.32 + 0.68 * np.clip(n @ self.light, 0, 1)
            base = np.tile(part.color, (len(face), 1))
            if part.load is not None and scene.load is not None:
                lv = scene.vertex_load(i)[::3]
                base = np.column_stack([np.interp(lv, [0, .45, .75, 1, 2, 2.4], ch) for ch in
                                        ([.10, .45, .97, .98, .98, .8], [.30, .72, .95, .60, .60, .08],
                                         [.66, .95, .86, .12, .12, .14])])
            push(pos, np.column_stack([base * shade[:, None], np.ones(len(face))]))
        for batches, m in scene.effects:
            for b in batches:
                if len(b.pos):
                    push(b.pos @ m[:3, :3].T + m[:3, 3], b.rgba.reshape(-1, 3, 4).mean(1))
        pts, dep, col = np.concatenate(polys), np.concatenate(depth), np.clip(np.concatenate(cols), 0, 1)
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setPen(Qt.NoPen)
        for i in np.argsort(-dep):
            painter.setBrush(QColor.fromRgbF(*[float(v) for v in col[i]]))
            painter.drawPolygon(QPolygonF([QPointF(*q) for q in pts[i]]))
        painter.end()
        return img


def aligned(show: FlightShow, other: FlightShow) -> FlightShow:
    """``show`` com os capítulos esticados até o fim dos de ``other`` (o último
    quadro fica parado), para nenhuma das duas ser cortada."""
    import copy

    dur = {c.key: c.duration for c in other.chapters}
    out = copy.copy(show)
    out.chapters = []
    for c in show.chapters:
        extra = dur.get(c.key, 0.0) - c.duration
        if extra > 1.0 / RATE:
            c = copy.copy(c)
            c.t = np.append(c.t, c.t[-1] + extra)
            c.data = {k: np.append(v, v[-1]) for k, v in c.data.items()}
            if c.loads is not None:
                c.loads = np.vstack([c.loads, c.loads[-1]])
        out.chapters.append(c)
    return out


# --------------------------------------------------------------------------- #
class Scene:
    """O que os renderizadores precisam para um instante."""

    def __init__(self, parts) -> None:
        self.parts = parts
        self.local = [np.eye(4) for _ in parts]
        self.model = np.eye(4)
        self.flatten = np.diag([1.0, 1.0, 0.0, 1.0])
        self.flatten[2, 3] = 0.006
        self.effects: List[Tuple[List[Batch], np.ndarray]] = []
        self.load: Optional[np.ndarray] = None
        self.part_load: List[Optional[np.ndarray]] = [None] * len(parts)
        #: Peças a partir deste índice não são desenhadas (a segunda aeronave).
        self.hidden_from = len(parts)
        self.vp = np.eye(4)
        self.eye = np.zeros(3)
        self.target = np.zeros(3)
        self.runway = False
        self.shadow = False

    def vertex_load(self, i: int) -> np.ndarray:
        """Carga por vértice: 0–1 (cl/clmax) ou 2 + severidade do estol."""
        k = self.parts[i].load
        side = k >= N_LOAD
        a = np.clip(k - np.where(side, N_LOAD, 0), 0, N_LOAD - 1.001)
        j = a.astype(int) + np.where(side, N_LOAD, 0)
        load = self.part_load[i] if self.part_load[i] is not None else self.load
        return load[j] * (1 - a % 1) + load[j + 1] * (a % 1)

    def project(self, p: np.ndarray, w: int, h: int) -> Optional[Tuple[float, float]]:
        q = self.vp @ np.array([*p, 1.0])
        if q[3] <= 0.05:
            return None
        return (float((q[0] / q[3] + 1) * w / 2), float((1 - q[1] / q[3]) * h / 2))


class FlightCanvas(QWidget):
    """A cena com os instrumentos. ``render(size)`` devolve o quadro pronto."""

    clicked = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(420, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.show_: Optional[FlightShow] = None
        self.time = 0.0
        self.layers = {k: on for k, _l, on in LAYERS}
        self.camera = "auto"
        self.orbit = [138.0, 20.0, 1.15]
        self._drag = None
        self.renderer = None
        self.reason = ""
        self._cache: Dict[tuple, np.ndarray] = {}
        self.scene: Optional[Scene] = None
        self.message = "Rode a simulação para ver o voo."
        #: Segunda aeronave, voando ao lado (comparação).
        self.other: Optional[FlightShow] = None
        self.names = ("A", "B")
        self._base: Optional[FlightShow] = None

    # -- dados ------------------------------------------------------------ #
    def set_show(self, show: Optional[FlightShow], other: Optional[FlightShow] = None,
                 names: Tuple[str, str] = ("A", "B")) -> None:
        """``other`` voa ao lado, no mesmo capítulo e no mesmo instante."""
        self._base = show
        self.other = other if show is not None else None
        self.names = names
        show = aligned(show, other) if show is not None and other is not None else show
        self.show_ = show
        self._cache = {}
        self.time = 0.0
        if show is None:
            self.scene = None
            self.update()
            return
        self.parts = build_parts(show.aircraft, show.wheels, show.tables.names, show.folder)
        self.fx = Effects(show)
        self.n_parts = len(self.parts)
        if self.other is not None:
            o = self.other
            self.parts = self.parts + build_parts(o.aircraft, o.wheels, o.tables.names, o.folder)
            self.fx2 = Effects(o)
        self.scene = Scene(self.parts)
        if self.renderer is None:
            try:
                self.renderer = GLRenderer()
            except Exception as exc:  # noqa: BLE001 - sem OpenGL: desenho por software
                self.renderer, self.reason = SoftRenderer(), str(exc)
        self.renderer.upload(self.parts)
        self.update()

    def seek(self, t: float) -> None:
        self.time = t
        self.update()

    def current(self):
        k, local = self.show_.locate(self.time)
        ch = self.show_.chapters[k]
        return ch, ch.frame(local)

    @staticmethod
    def _cg(show) -> Tuple[float, float, float]:
        return (show.aircraft.cg_x, 0.0, show.aircraft.cg_z)

    def other_frame(self, ch, f):
        """``(capítulo, quadro)`` da segunda aeronave, já na posição ao lado."""
        if self.other is None:
            return None
        c = next((c for c in self.other.chapters if c.key == ch.key), None)
        if c is None:
            return None
        g = c.frame(min(f["t"], c.duration))
        gap = 0.62 * (self.show_.aircraft.reference_span + self.other.aircraft.reference_span)
        if ch.key in GROUND:                 # pistas paralelas: quem sai do chão antes aparece à frente
            g["y"] = g["y"] + gap
        else:                                # em voo, lado a lado; os números mostram as diferenças
            g["x"], g["y"], g["h"] = f["x"], f["y"] + gap, f["h"]
        return c, g

    # -- câmera ------------------------------------------------------------ #
    def _view(self, key: str) -> Tuple[float, float, float, int]:
        cam = CHAPTER_VIEW.get(key, "34") if self.camera == "auto" else self.camera
        if cam == "livre":
            return (*self.orbit, 0)
        return VIEWS[cam]

    def _setup_camera(self, ch, f, w: int, h: int, second: Optional[Dict[str, float]] = None) -> None:
        sc, sh = self.scene, self.show_
        az, el, dist, focus = self._view(ch.key)
        cg = np.array([f["x"], -f["y"], f["h"]])
        span = sh.aircraft.reference_span
        target = cg.copy()
        if focus == 1:
            p = np.array([0.5 * (sh.aircraft.cg_x + self.fx.tail_x) + 0.12, 0.0, sh.aircraft.cg_z, 1.0])
            target = (sc.model @ p)[:3]
        if second is not None:
            # Duas aeronaves: por trás e do alto, com as duas no quadro.
            if self.camera == "auto":
                az, el, dist = (160.0, 14.0, 1.0) if ch.key in GROUND else (180.0, 30.0 if ch.key in (
                    "estol", "progressao", "esteiras") else 14.0, 1.0)
            other = np.array([second["x"], -second["y"], second["h"]])
            target = 0.5 * (cg + other)
            dist = dist * (1.0 + float(np.linalg.norm(other - cg)) / span) * 1.28
            target[2] += 0.04 * float(np.linalg.norm(other - cg))
        # De lado, por trás e na decolagem a câmera segue o rumo, não a atitude.
        yaw = az - (f["psi"] if second is None else 0.0)
        a, e = math.radians(yaw), math.radians(el)
        d = dist * span * (1.0 if w / h >= 1.5 else 1.5 / (w / h)) * 1.15
        eye = target + d * np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
        eye[2] = max(eye[2], 0.10)
        sc.eye, sc.target = eye, target
        sc.vp = perspective(36.0, w / h, 0.05, 3000.0) @ look_at(eye, target)

    # -- quadro ------------------------------------------------------------ #
    def render(self, size: QSize) -> QImage:
        ch, f = self.current()
        sc = self.scene
        w, h = size.width(), size.height()
        t = self.time
        ground = ch.key in GROUND
        sc.runway, sc.shadow = ground, ground
        pairs = [(self.show_, self.fx, f, 0, self.n_parts)]
        other = self.other_frame(ch, f)
        if other is not None:
            pairs.append((self.other, self.fx2, other[1], self.n_parts, len(self.parts)))
        sc.model = model_matrix(f, self._cg(self.show_))
        sc.hidden_from = pairs[-1][4]
        back = np.linalg.inv(sc.model)
        models = [sc.model] + [model_matrix(p[2], self._cg(p[0])) for p in pairs[1:]]
        sc.load = None
        states = []
        for (sh, _fx, fr, a, b), model in zip(pairs, models):
            defl = {"roll": fr["da"], "pitch": fr["de"], "yaw": fr["dr"]}
            shift = np.eye(4) if a == 0 else back @ model
            for i in range(a, b):
                p = self.parts[i]
                sc.local[i] = shift @ (hinge_matrix(p, part_deflection(p, defl)) if p.control or p.more else np.eye(4))
            ratio, sev = strip_state(sh.tables, fr)
            moving = fr["v"] > 0.35 * sh.v_stall
            if self.layers["load"]:
                q = min(1.0, (fr["v"] / sh.v_stall) ** 2) if ground else 1.0
                sc.load = np.where(sev > 0, 2.0 + sev, np.clip(ratio * q, 0.0, 1.0)) if moving else np.zeros_like(ratio)
                for i in range(a, b):
                    sc.part_load[i] = sc.load
            states.append((sev, moving))
        self._setup_camera(ch, f, w, h, pairs[1][2] if len(pairs) > 1 else None)
        labels: List[tuple] = []
        sc.effects = []
        for (sh, fxs, fr, _a, _b), model, (sev, moving) in zip(pairs, models, states):
            eye = np.linalg.solve(model, np.array([*sc.eye, 1.0]))[:3]
            fx: List[Batch] = []
            if self.layers["wake"] and moving:
                fx += fxs.wing_wake(fr, t, eye)
            if self.layers["prop"]:
                fx += fxs.propwash(fr, t, eye)
            fx += fxs.propeller(fr, t)
            if self.layers["wool"]:
                fx += fxs.wool(fr, t, sev if moving else np.zeros_like(sev), eye)
            if self.layers["load"] and moving:
                fx += fxs.separation(fr, t, sev, eye)
            if self.layers["forces"]:
                b, lab = fxs.forces(fr, model, eye)
                fx += b
                if model is sc.model:
                    labels = lab
            sc.effects.append((fx, model))
        if ground and np.max(np.abs(ch.data.get("wind", np.zeros(1)))) > 0.05:
            sc.effects.append((self.fx.windsock(f, t, sc.eye, 4.6 if other is not None else 0.0), np.eye(4)))
        sev = states[0][0]
        try:
            img = self.renderer.draw(size, sc)
        except Exception as exc:  # noqa: BLE001 - contexto perdido (troca de placa, suspensão)
            self.renderer, self.reason = SoftRenderer(), str(exc)
            self.renderer.upload(self.parts)
            img = self.renderer.draw(size, sc)
        painter = QPainter(img)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        try:
            Hud(painter, w, h, self).paint(ch, f, labels, sev, other)
        finally:
            painter.end()
        return img

    def series(self, ch, key: str, second: bool = False) -> np.ndarray:
        """Série de um capítulo; as que começam por ``_`` saem das tabelas."""
        if not key.startswith("_"):
            return ch.data[key]
        k = (ch.key, key, second)
        if k not in self._cache:
            tab, a = (self.other if second else self.show_).tables, ch.data["alpha"]
            self._cache[k] = {
                "_cl": lambda: np.interp(a, tab.alpha, tab.cl),
                "_eps": lambda: np.interp(a, tab.alpha, tab.eps),
                "_qt": lambda: 100 * np.interp(a, tab.alpha, tab.q_tail),
                "_stall": lambda: np.array([100 * tab.stalled_fraction(x) for x in a]),
                "_roll": lambda: np.array([100 * tab.retained("roll", x) for x in a]),
                "_pitch": lambda: np.array([100 * tab.retained("pitch", x) for x in a])}[key]()
        return self._cache[k]

    # -- Qt ----------------------------------------------------------------- #
    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        if self.show_ is None:
            p.fillRect(self.rect(), QColor.fromRgbF(*SKY))
            p.setPen(QColor("#8FA3BF"))
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
            return
        dpr = min(self.devicePixelRatioF(), 2.0)
        size = QSize(max(int(self.width() * dpr), 16), max(int(self.height() * dpr), 16))
        p.drawImage(QRectF(self.rect()), self.render(size))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self._drag = e.position()
        self.setFocus()

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._drag is None or self.show_ is None:
            return
        if self.camera != "livre":
            az, el, dist, _ = self._view(self.current()[0].key)
            self.orbit = [az, el, dist]
            self.camera = "livre"
            self.clicked.emit()
        d = e.position() - self._drag
        self._drag = e.position()
        self.orbit[0] -= 0.35 * d.x()
        self.orbit[1] = float(np.clip(self.orbit[1] + 0.30 * d.y(), -30, 89))
        self.update()

    def mouseReleaseEvent(self, _e) -> None:  # noqa: N802
        self._drag = None

    def wheelEvent(self, e) -> None:  # noqa: N802
        if self.show_ is None:
            return
        if self.camera != "livre":
            az, el, dist, _ = self._view(self.current()[0].key)
            self.orbit = [az, el, dist]
            self.camera = "livre"
            self.clicked.emit()
        self.orbit[2] = float(np.clip(self.orbit[2] * 0.999 ** e.angleDelta().y(), 0.25, 8.0))
        self.update()
        e.accept()


# --------------------------------------------------------------------------- #
def _n(v: float, d: int = 1) -> str:
    s = f"{v:.{d}f}".replace(".", ",")
    return s.replace("-", "−") if float(f"{v:.{d}f}") != 0 else f"{0:.{d}f}".replace(".", ",")


class Hud:
    """Instrumentos sobre a cena, na escala da altura da imagem."""

    TEXT, MUTED = QColor("#E6EDF7"), QColor("#9DB2CE")
    BLUE, ORANGE, GREEN = QColor("#5FB3F2"), QColor("#F7A833"), QColor("#4BE3C2")
    YELLOW = QColor("#FFE14D")

    def __init__(self, p: QPainter, w: int, h: int, canvas: FlightCanvas) -> None:
        self.p, self.w, self.h, self.c = p, w, h, canvas
        self.u = min(h / 640.0, w / 990.0)

    def font(self, px: float, bold: bool = False) -> QFont:
        f = QFont(self.c.font())
        f.setPixelSize(max(int(px * self.u), 7))
        f.setWeight(QFont.DemiBold if bold else QFont.Normal)
        return f

    def text(self, x: float, y: float, s: str, px: float, color=None, bold=False, align="l") -> float:
        f = self.font(px, bold)
        self.p.setFont(f)
        width = QFontMetricsF(f).horizontalAdvance(s)
        x = x - (width if align == "r" else width / 2 if align == "c" else 0)
        self.p.setPen(QColor(4, 10, 20, 170))
        self.p.drawText(QPointF(x + 1, y + 1), s)
        self.p.setPen(color or self.TEXT)
        self.p.drawText(QPointF(x, y), s)
        return width

    def panel(self, x, y, w, h) -> None:
        self.p.setPen(QPen(QColor(70, 104, 150, 120), 1))
        self.p.setBrush(QColor(9, 18, 33, 178))
        self.p.drawRoundedRect(QRectF(x, y, w, h), 7 * self.u, 7 * self.u)

    # ------------------------------------------------------------------ #
    def paint(self, ch, f, labels, sev, other=None) -> None:
        u = self.u
        if self.c.layers["cg"]:
            self.markers(ch, f)
        for s, pt, col in labels:
            q = self.c.scene.project((self.c.scene.model @ np.array([*pt, 1.0]))[:3], self.w, self.h)
            if q:
                self.text(q[0] + 6 * u, q[1], s, 13, QColor.fromRgbF(*[float(v) for v in col]), True)
        if ch.key in GROUND:
            self.distances(ch, f)
        if other is not None:
            self.name_tags(f, other[1])
        self.text(20 * u, 38 * u, ch.label, 24, bold=True)
        if ch.note and other is None:
            self.text(20 * u, 58 * u, ch.note, 12, self.MUTED)
        self.events(ch, f, other is not None)
        if self.c.layers["data"]:
            self.telemetry(ch, f)
            self.controls(f, self.c.show_, "A" if other is not None else "")
            if other is not None:
                self.controls(other[1], self.c.other, "B", 1)
            if other is not None:
                self.compare(ch, other[0])
            else:
                self.results(ch, f)
        if self.c.layers["load"]:
            self.legend(sev)
        if self.c.layers["charts"]:
            self.charts(ch, f, other[0] if other is not None else None)

    def name_tags(self, f, g) -> None:
        for fr, name, col in ((f, self.c.names[0], self.BLUE), (g, self.c.names[1], self.YELLOW)):
            q = self.c.scene.project(np.array([fr["x"], -fr["y"], fr["h"] + 0.42]), self.w, self.h)
            if q:
                self.text(q[0], q[1], name, 17, col, True, "c")

    def compare(self, ch, c2) -> None:
        """Os números das duas aeronaves, lado a lado."""
        u, b = self.u, dict(c2.metrics)
        rows = [(k, v, b[k]) for k, v in ch.metrics if k in b][:9]
        if not rows:
            return
        f1, f2 = self.font(12), self.font(12, True)
        m1, m2 = QFontMetricsF(f1), QFontMetricsF(f2)
        wa, wb = (max([m2.horizontalAdvance(r[k]) for r in rows] + [40 * u]) for k in (1, 2))
        w = min(max(m1.horizontalAdvance(r[0]) for r in rows) + wa + wb + 52 * u, 0.62 * self.w)
        x, y = self.w - w - 12 * u, 14 * u
        self.panel(x, y, w, (21 * len(rows) + 34) * u)
        self.text(x + w - 24 * u - wb, y + 18 * u, "A", 13, self.BLUE, True, "r")
        self.text(x + w - 10 * u, y + 18 * u, "B", 13, self.YELLOW, True, "r")
        for i, (k, va, vb) in enumerate(rows):
            yy = y + (21 * i + 40) * u
            self.text(x + 10 * u, yy, m1.elidedText(k, Qt.ElideRight, max(w - wa - wb - 46 * u, 40 * u)), 12, self.MUTED)
            self.text(x + w - 24 * u - wb, yy, va, 12, bold=True, align="r")
            self.text(x + w - 10 * u, yy, vb, 12, bold=True, align="r")

    def markers(self, ch, f) -> None:
        sh, sc, p, u = self.c.show_, self.c.scene, self.p, self.u
        pl = sh.aircraft
        q = sc.project((sc.model @ np.array([pl.cg_x, 0, pl.cg_z, 1.0]))[:3], self.w, self.h)
        if q is None:
            return
        r = 9 * u
        p.setPen(QPen(QColor("#0B1422"), 1.5 * u))
        p.setBrush(QColor("#FFD23F"))
        box = QRectF(q[0] - r, q[1] - r, 2 * r, 2 * r)
        p.drawEllipse(box)
        p.setBrush(QColor("#0B1422"))
        p.drawPie(box, 0, 90 * 16)
        p.drawPie(box, 180 * 16, 90 * 16)
        self.text(q[0] + 13 * u, q[1] - 8 * u, "CG", 13, QColor("#FFD23F"), True)
        n = sc.project((sc.model @ np.array([sh.neutral_point, 0, pl.cg_z, 1.0]))[:3], self.w, self.h)
        if n is not None and math.isfinite(sh.neutral_point) and math.hypot(n[0] - q[0], n[1] - q[1]) > 13 * u:
            p.setPen(QPen(QColor("#0B1422"), 1.5 * u))
            p.setBrush(self.GREEN)
            p.drawPolygon(QPolygonF([QPointF(n[0], n[1] - 7 * u), QPointF(n[0] + 7 * u, n[1] + 6 * u),
                                     QPointF(n[0] - 7 * u, n[1] + 6 * u)]))
            self.text(n[0] + 10 * u, n[1] + 17 * u, "PN", 12, self.GREEN, True)

    def distances(self, ch, f) -> None:
        sc = self.c.scene
        side = -2.4 if sc.eye[1] > 0 else 2.4                  # do outro lado da pista
        x0 = int(f["x"] // 10) * 10
        for x in range(max(x0 - 20, 0), x0 + 60, 10):
            q = sc.project(np.array([x, side, 0.0]), self.w, self.h)
            if q and 0 < q[0] < self.w and 80 * self.u < q[1] < self.h:
                d = float(np.linalg.norm(sc.eye - np.array([x, side, 0])))
                px = float(np.clip(75 / d, 0, 16))
                if px > 5.5:
                    self.text(q[0], q[1], f"{x} m", px, QColor(230, 237, 247, 200), True, "c")
        # Marcas de rotação, saída do chão e toque.
        for te, txt in ch.events:
            if f["t"] < te:
                continue
            x = float(np.interp(te, ch.t, ch.data["x"]))
            y = float(np.interp(te, ch.t, ch.data["y"]))
            a = sc.project(np.array([x, -y - 2.0, 0.01]), self.w, self.h)
            b = sc.project(np.array([x, -y + 2.0, 0.01]), self.w, self.h)
            if a and b:
                self.p.setPen(QPen(self.ORANGE, 2.2 * self.u))
                self.p.drawLine(QPointF(*a), QPointF(*b))

    def events(self, ch, f, left: bool = False) -> None:
        active = [(te, s) for te, s in ch.events if 0 <= f["t"] - te < 2.6]
        if not active:
            return
        te, s = active[-1]
        k = min(1.0, (f["t"] - te) / 0.15, (2.6 - (f["t"] - te)) / 0.4)
        fnt = self.font(18, True)
        width = QFontMetricsF(fnt).horizontalAdvance(s) + 34 * self.u
        x, y = (20 * self.u, 56 * self.u) if left else ((self.w - width) / 2, 78 * self.u)
        self.p.setOpacity(max(k, 0.0))
        self.p.setPen(Qt.NoPen)
        self.p.setBrush(QColor(247, 168, 51, 235))
        self.p.drawRoundedRect(QRectF(x, y, width, 34 * self.u), 17 * self.u, 17 * self.u)
        self.p.setFont(fnt)
        self.p.setPen(QColor("#10182A"))
        self.p.drawText(QRectF(x, y, width, 34 * self.u), Qt.AlignCenter, s)
        self.p.setOpacity(1.0)

    def telemetry(self, ch, f) -> None:
        u = self.u
        items = [("t", _n(f["t"], 2) + " s"), ("V", _n(f["v"]) + " m/s"), ("α", _n(f["alpha"]) + "°"),
                 ("θ", _n(f["theta"]) + "°")]
        if ch.key == "decolagem":
            items += [("pista", _n(f["x"]) + " m"), ("altura", _n(max(f["h"] - float(ch.data["h"][0]), 0), 2) + " m"),
                      ("no trem", f"{min(100, max(0, 100 * float(np.sum(f['loads'])) / (self.c.show_.mass * 9.80665))):.0f} % W")]
        elif ch.key in ("esteiras", "progressao"):
            t = self.c.show_.tables
            items += [("ε", _n(t.at(t.eps, f["alpha"])) + "°"),
                      ("α cauda", _n(f["alpha"] + self.c.show_.aircraft.horizontal_tail.incidence
                                     - t.at(t.eps, f["alpha"])) + "°" if self.c.show_.aircraft.horizontal_tail else "—"),
                      ("q cauda", f"{100 * t.at(t.q_tail, f['alpha']):.0f} %")]
        elif ch.key == "pouso":
            items += [("altura", _n(max(f["h"] - float(ch.data["h"][-1]), 0), 2) + " m"), ("φ", _n(f["phi"], 0) + "°"),
                      ("ψ", _n(f["psi"], 0) + "°")]
        else:
            items += [("φ", _n(f["phi"], 0) + "°"), ("β", _n(f["beta"]) + "°"), ("altura", _n(f["h"]) + " m")]
        if abs(f.get("wind", 0.0)) > 0.05:
            items.append(("través [m/s]", f"{_n(abs(f['wind']))} {'dir.' if f['wind'] > 0 else 'esq.'}"))
        w, x, y = 86 * u, 20 * u, self.h - 62 * u
        self.panel(x - 8 * u, y - 8 * u, w * len(items) + 8 * u, 52 * u)
        for i, (k, v) in enumerate(items):
            self.text(x + i * w, y + 9 * u, k, 11, self.MUTED)
            self.text(x + i * w, y + 32 * u, v, 16, bold=True)

    def controls(self, f, show, name: str = "", row: int = 0) -> None:
        """Deflexão de cada comando e quanto dele ainda age."""
        t, u, p = show.tables, self.u, self.p
        rows = [(r, control_words(n, getattr(t, "elevon", False)), f[k]) for r, n, k in (("roll", "aileron", "da"), ("pitch", "profundor", "de"),
                                             ("yaw", "leme", "dr")) if r in t.names]
        if not rows:
            return
        w, rh = 268 * u, 33 * u
        x, y = 12 * u, self.h - 84 * u - (rh * len(rows) + 22 * u) * (row + 1) - 6 * u * row
        self.panel(x, y, w, rh * len(rows) + 22 * u)
        if name:
            used = self.text(x + 10 * u, y + 15 * u, name, 13, self.BLUE if row == 0 else self.YELLOW, True)
        else:
            used = self.text(x + 10 * u, y + 15 * u, "deflexão", 10, self.MUTED)
        # Em janela pequena a letra para de encolher: o título longo não cabe.
        head = "eficácia (100 %: α de 4°, sem jato)"
        if QFontMetricsF(self.font(10)).horizontalAdvance(head) > w - 26 * u - used:
            head = "eficácia"
        self.text(x + w - 10 * u, y + 15 * u, head, 10, self.MUTED, align="r")
        for i, (role, name, d) in enumerate(rows):
            yy = y + 20 * u + i * rh
            lim = math.degrees(t.limits.get(role, 0.4))
            used = self.text(x + 186 * u, yy + 12 * u, _n(d) + "°", 12, self.ORANGE, True, "r")
            fit = QFontMetricsF(self.font(12, True)).elidedText(name, Qt.ElideRight, 170 * u - used)
            self.text(x + 10 * u, yy + 12 * u, fit, 12, bold=True)
            bx, bw, by = x + 10 * u, 176 * u, yy + 18 * u
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(60, 86, 122))
            p.drawRoundedRect(QRectF(bx, by, bw, 5 * u), 2 * u, 2 * u)
            c = bx + bw / 2
            v = float(np.clip(d / lim, -1, 1)) * bw / 2
            p.setBrush(self.ORANGE)
            p.drawRect(QRectF(min(c, c + v), by, abs(v), 5 * u))
            p.setBrush(self.TEXT)
            p.drawRect(QRectF(c - 0.7 * u, by - 2 * u, 1.4 * u, 9 * u))
            keep = t.retained(role, f["alpha"]) * t.prop_gain(role, max(f["v"], 1.0), f["throttle"])
            col = self.GREEN if keep >= 0.95 else self.TEXT if keep >= 0.75 else QColor("#FF7A7A")
            self.text(x + w - 10 * u, yy + 19 * u, f"{100 * keep:.0f} %", 16, col, True, "r")

    def results(self, ch, f) -> None:
        """Números do capítulo; os que dependem de um evento aparecem depois dele."""
        if not ch.metrics:
            return
        u = self.u
        last = max((t for t, _s in ch.events), default=0.0)
        rows = ch.metrics[:9]
        f1, f2 = self.font(12), self.font(13, True)
        m1, m2 = QFontMetricsF(f1), QFontMetricsF(f2)
        w = min(max(m1.horizontalAdvance(k) + m2.horizontalAdvance(v) for k, v in rows) + 38 * u, 0.44 * self.w)
        x, y = self.w - w - 12 * u, 14 * u
        if ch.key == "decolagem" and f["t"] < last:
            rows = [r for r in rows if r[0].startswith("início da rotação")] if any(
                f["t"] >= t for t, _ in ch.events) else []
            if not rows:
                return
        self.panel(x, y, w, (22 * len(rows) + 12) * u)
        for i, (k, v) in enumerate(rows):
            yy = y + (22 * i + 22) * u
            room = w - 26 * u - m2.horizontalAdvance(v)
            self.text(x + 10 * u, yy, m1.elidedText(k, Qt.ElideRight, max(room, 40 * u)), 12, self.MUTED)
            self.text(x + w - 10 * u, yy, v, 13, bold=True, align="r")

    def legend(self, sev) -> None:
        p, u = self.p, self.u
        x, y, w = 300 * u, self.h - 100 * u, 150 * u
        g = QLinearGradient(x, 0, x + w, 0)
        for s, c in ((0, "#1A4DA8"), (.45, "#73B8F2"), (.75, "#F7F2DB"), (1, "#FA991F")):
            g.setColorAt(s, QColor(c))
        self.text(x, y - 5 * u, "cl / clmax da seção", 11, self.MUTED)
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawRect(QRectF(x, y, w, 8 * u))
        p.setBrush(QColor("#DB1A29"))
        p.drawRect(QRectF(x + w + 8 * u, y, 26 * u, 8 * u))
        p.setPen(QPen(QColor("#4D050F"), 2 * u))
        for k in range(4):
            p.drawLine(QPointF(x + w + (11 + 6 * k) * u, y + 8 * u), QPointF(x + w + (15 + 6 * k) * u, y))
        self.text(x + w + 40 * u, y + 8 * u, "estolada" + (f": {100 * float(np.mean(sev > 0)):.0f} % da envergadura"
                                                            if np.any(sev > 0) else ""), 11,
                  QColor("#FF8A8A") if np.any(sev > 0) else self.MUTED)

    def charts(self, ch, f, second=None) -> None:
        p, u = self.p, self.u
        elevon = getattr(self.c.show_.tables, "elevon", False)
        specs = [(k, control_words(lab, elevon)) for k, lab in CHARTS.get(ch.key, ())
                 if k.startswith("_") or k in ch.data]
        if second is not None:
            specs = [(k, "φ [°]" if k == "phi" else lab) for k, lab in specs][:4]
        w, h = 250 * u, 66 * u
        x = self.w - w - 12 * u
        y0 = self.h - 14 * u - len(specs) * (h + 6 * u)
        for i, (key, label) in enumerate(specs):
            y = y0 + i * (h + 6 * u)
            v = self.c.series(ch, key)
            asked = ch.data.get("want") if key == "phi" and second is None else None
            twin = self.c.series(second, key, True) if second is not None else None
            lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
            if asked is not None:
                lo, hi = min(lo, float(asked.min())), max(hi, float(asked.max()))
            if twin is not None:
                lo, hi = min(lo, float(np.nanmin(twin))), max(hi, float(np.nanmax(twin)))
            pad = max(0.08 * (hi - lo), 1e-3)
            lo, hi = lo - pad, hi + pad
            self.panel(x, y, w, h)
            ax, aw, ay, ah = x + 8 * u, w - 16 * u, y + 20 * u, h - 26 * u
            px = lambda t: ax + aw * t / max(ch.duration, 1e-9)
            py = lambda q: ay + ah * (1 - (q - lo) / (hi - lo))
            if lo < 0 < hi:
                p.setPen(QPen(QColor(120, 150, 190, 90), 1))
                p.drawLine(QPointF(ax, py(0)), QPointF(ax + aw, py(0)))
            p.setPen(QPen(QColor(247, 168, 51, 110), 1, Qt.DashLine))
            for te, _s in ch.events:
                p.drawLine(QPointF(px(te), ay), QPointF(px(te), ay + ah))
            step = max(1, len(v) // 240)
            path = QPainterPath(QPointF(px(ch.t[0]), py(v[0])))
            for t, q in zip(ch.t[step::step], v[step::step]):
                path.lineTo(px(t), py(q))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(95, 179, 242, 110), 1.6 * u))
            p.drawPath(path)
            p.save()
            p.setClipRect(QRectF(ax, ay - 2, px(f["t"]) - ax, ah + 4))
            p.setPen(QPen(self.BLUE, 2.4 * u))
            p.drawPath(path)
            p.restore()
            if asked is not None:
                want = QPainterPath(QPointF(px(ch.t[0]), py(asked[0])))
                for t, q in zip(ch.t[1:], asked[1:]):
                    want.lineTo(px(t), py(q))
                p.setPen(QPen(self.ORANGE, 1.8 * u, Qt.DashLine))
                p.drawPath(want)
            if twin is not None:
                k = max(1, len(twin) // 240)
                line = QPainterPath(QPointF(px(second.t[0]), py(twin[0])))
                for t, q in zip(second.t[k::k], twin[k::k]):
                    line.lineTo(px(t), py(q))
                p.save()
                p.setClipRect(QRectF(ax, ay - 2, px(f["t"]) - ax, ah + 4))
                p.setPen(QPen(self.YELLOW, 2.0 * u, Qt.DashLine))
                p.drawPath(line)
                p.restore()
            now = float(np.interp(f["t"], ch.t, v))
            p.setPen(Qt.NoPen)
            p.setBrush(self.TEXT)
            p.drawEllipse(QPointF(px(f["t"]), py(now)), 3.4 * u, 3.4 * u)
            self.text(x + 8 * u, y + 14 * u, label, 11, self.MUTED)
            self.text(x + w - 8 * u, y + 14 * u, _n(now, 0 if hi - lo > 40 else 1 if hi - lo > 3 else 2), 12, bold=True,
                      align="r")


# --------------------------------------------------------------------------- #
class Timeline(QSlider):
    """Barra de quadros com os capítulos marcados."""

    def __init__(self) -> None:
        super().__init__(Qt.Horizontal)
        self.show_: Optional[FlightShow] = None
        self.setMinimumHeight(34)

    def _x(self, t: float) -> float:
        return 8 + (self.width() - 16) * t / max(self.show_.duration, 1e-9)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.palette()
        base, text, accent = pal.mid().color(), pal.windowText().color(), QColor("#2F8FD8")
        y = 24
        if self.show_ is None:
            p.fillRect(QRectF(8, y - 3, self.width() - 16, 6), base)
            return
        f = QFont(self.font())
        f.setPointSizeF(max(f.pointSizeF() - 1.5, 6.5))
        p.setFont(f)
        now = self.value() / RATE
        for s, c in zip(self.show_.starts(), self.show_.chapters):
            a, b = self._x(s), self._x(s + c.duration)
            on = s <= now <= s + c.duration
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(47, 143, 216, 120 if on else 55))
            p.drawRoundedRect(QRectF(a + 1, y - 4, b - a - 2, 8), 3, 3)
            p.setPen(text)
            p.drawText(QRectF(a + 2, 0, b - a - 4, 17), Qt.AlignLeft | Qt.AlignVCenter,
                       QFontMetricsF(f).elidedText(c.label, Qt.ElideRight, b - a - 4))
            p.setPen(QPen(QColor("#F7A833"), 2))
            for te, _t in c.events:
                p.drawLine(QPointF(self._x(s + te), y - 5), QPointF(self._x(s + te), y + 5))
        p.setPen(QPen(QColor("#FFFFFF"), 2))
        p.setBrush(accent)
        p.drawEllipse(QPointF(self._x(now), y), 7, 7)

    def _set(self, e) -> None:
        u = (e.position().x() - 8) / max(self.width() - 16, 1)
        self.setValue(int(round(np.clip(u, 0, 1) * self.maximum())))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self.sliderPressed.emit()
        self._set(e)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if e.buttons():
            self._set(e)


class FlightPlayer(QWidget):
    """A vista com os controles de reprodução, camadas, câmera e exportação."""

    def __init__(self) -> None:
        super().__init__()
        self.canvas = FlightCanvas()
        self.canvas.clicked.connect(lambda: self._sync_camera("livre"))
        self.line = Timeline()
        self.line.valueChanged.connect(self._moved)
        self.line.sliderPressed.connect(self.pause)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self._clock = 0.0
        self._pos = 0.0
        self._window = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.line)
        row = QHBoxLayout()
        row.setSpacing(4)

        def button(text, tip, fn, width=34):
            b = QPushButton(icon(text, ICON), "")
            b.setStyleSheet("padding: 4px;")
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.setFixedWidth(width)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(fn)
            row.addWidget(b)
            return b

        button("first", "Capítulo anterior (Page Up)", lambda: self.jump(-1))
        button("back", "Quadro anterior (←; Shift+← volta 10)", lambda: self.step(-1))
        self.play_btn = button("play", "Reproduzir ou pausar (espaço)", self.toggle, 44)
        button("next", "Próximo quadro (→; Shift+→ avança 10)", lambda: self.step(1))
        button("last", "Próximo capítulo (Page Down)", lambda: self.jump(1))
        self.speed = ComboBox()
        for s in (0.1, 0.25, 0.5, 1.0, 2.0):
            self.speed.addItem(f"{s:g}×".replace(".", ","), s)
        self.speed.setCurrentIndex(3)
        self.speed.setToolTip("Velocidade da reprodução")
        row.addWidget(self.speed)
        self.loop = QCheckBox("repetir capítulo")
        row.addWidget(self.loop)
        self.info = QLabel("")
        self.info.setObjectName("Hint")
        # O texto cresce com o voo; não pode alargar a página.
        self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addStretch(1)
        row.addWidget(QLabel("Câmera"))
        self.cam = ComboBox()
        for k, v in CAMERAS.items():
            self.cam.addItem(v, k)
        self.cam.currentIndexChanged.connect(self._camera)
        self.cam.setToolTip("Arraste na vista para girar e use a roda do mouse para aproximar.")
        row.addWidget(self.cam)
        lay.addLayout(row)
        grid = QGridLayout()
        grid.setVerticalSpacing(4)
        grid.setHorizontalSpacing(12)
        self.boxes = {}
        for i, (key, label, on) in enumerate(LAYERS):
            b = QCheckBox(label)
            b.setChecked(on)
            b.toggled.connect(lambda v, k=key: self._layer(k, v))
            self.boxes[key] = b
            grid.addWidget(b, i // 4, i % 4)
        lay.addLayout(grid)
        row = QHBoxLayout()
        self.full_btn = QPushButton("Tela cheia")
        self.full_btn.clicked.connect(self.fullscreen)
        self.png_btn = QPushButton("Salvar quadro (PNG)…")
        self.png_btn.clicked.connect(self.save_png)
        self.mp4_btn = QPushButton("Exportar vídeo…")
        self.mp4_btn.clicked.connect(self.export_video)
        for b in (self.full_btn, self.png_btn, self.mp4_btn):
            b.setFocusPolicy(Qt.NoFocus)
            row.addWidget(b)
        row.addWidget(self.info, 1)     # aqui há espaço; ao lado da câmera o texto ficava com 30 px
        lay.addLayout(row)
        self.set_show(None)

    # ------------------------------------------------------------------ #
    @property
    def show_(self) -> Optional[FlightShow]:
        return self.canvas.show_

    def set_show(self, show: Optional[FlightShow], other: Optional[FlightShow] = None,
                 names: Tuple[str, str] = ("A", "B")) -> None:
        self.pause()
        self.canvas.set_show(show, other, names)
        show = self.canvas.show_              # com duas aeronaves, os capítulos vão até a mais demorada
        self.line.show_ = show
        on = show is not None
        for w in (self.line, self.play_btn, self.png_btn, self.mp4_btn, self.full_btn):
            w.setEnabled(on)
        self.line.setRange(0, int(math.floor(show.duration * RATE)) if on else 0)
        self.line.setValue(0)
        self._moved(0)

    def _moved(self, frame: int) -> None:
        t = frame / RATE
        if not self.timer.isActive():
            self._pos = t
        if self.show_ is None:
            self.info.setText("")
            return
        self.canvas.seek(t)
        k, local = self.show_.locate(t)
        self.info.setText(f"quadro {frame}/{self.line.maximum()} · {self.show_.chapters[k].label} "
                          f"{_n(local, 2)} s" + ("  · sem OpenGL (vista simplificada)"
                                                 if isinstance(self.canvas.renderer, SoftRenderer) else ""))

    # -- reprodução --------------------------------------------------------- #
    def toggle(self) -> None:
        self.pause() if self.timer.isActive() else self.play()

    def play(self) -> None:
        if self.show_ is None:
            return
        if self.line.value() >= self.line.maximum():
            self.line.setValue(0)
        self._pos = self.line.value() / RATE
        self._clock = time.perf_counter()
        self.timer.start()
        self.play_btn.setIcon(icon("pause", ICON))

    def pause(self) -> None:
        self.timer.stop()
        self.play_btn.setIcon(icon("play", ICON))

    def _tick(self) -> None:
        now = time.perf_counter()
        dt = min(now - self._clock, 0.25) * float(self.speed.currentData())
        self._clock = now
        k, local = self.show_.locate(self._pos)
        nxt = self._pos + dt
        if self.loop.isChecked() and local + dt >= self.show_.chapters[k].duration:
            nxt = self.show_.starts()[k]
        self._pos = nxt
        if nxt >= self.show_.duration:
            self.line.setValue(self.line.maximum())
            self.pause()
            return
        self.line.setValue(int(nxt * RATE))

    def step(self, n: int) -> None:
        self.pause()
        self.line.setValue(self.line.value() + n)

    def jump(self, d: int) -> None:
        if self.show_ is None:
            return
        t = self.line.value() / RATE
        k, local = self.show_.locate(t)
        if d < 0 and local > 0.6:
            d = 0
        k = int(np.clip(k + d, 0, len(self.show_.chapters) - 1))
        self._pos = self.show_.starts()[k]
        self.line.setValue(int(math.ceil(self._pos * RATE)))

    def go_to(self, key: str) -> None:
        """Vai ao capítulo de chave ``key``."""
        for s, c in zip(self.show_.starts(), self.show_.chapters):
            if c.key == key:
                self._pos = s
                self.line.setValue(int(math.ceil(s * RATE)))

    def keyPressEvent(self, e) -> None:  # noqa: N802
        big = 10 if e.modifiers() & Qt.ShiftModifier else 1
        act = {Qt.Key_Space: self.toggle, Qt.Key_Left: lambda: self.step(-big), Qt.Key_Right: lambda: self.step(big),
               Qt.Key_PageUp: lambda: self.jump(-1), Qt.Key_PageDown: lambda: self.jump(1),
               Qt.Key_Home: lambda: self.line.setValue(0),
               Qt.Key_End: lambda: self.line.setValue(self.line.maximum())}.get(e.key())
        if act is not None and self.show_ is not None:
            act()
        else:
            super().keyPressEvent(e)

    def hideEvent(self, e) -> None:  # noqa: N802
        self.pause()
        super().hideEvent(e)

    # -- vista --------------------------------------------------------------- #
    def _camera(self) -> None:
        key = self.cam.currentData()
        if key == "livre" and self.canvas.camera != "livre" and self.show_ is not None:
            self.canvas.orbit = list(self.canvas._view(self.canvas.current()[0].key)[:3])
        self.canvas.camera = key
        self.canvas.update()

    def _sync_camera(self, key: str) -> None:
        self.cam.blockSignals(True)
        self.cam.setCurrentIndex(self.cam.findData(key))
        self.cam.blockSignals(False)

    def _layer(self, key: str, value: bool) -> None:
        self.canvas.layers[key] = value
        self.canvas.update()

    def fullscreen(self) -> None:
        """A vista sozinha em tela cheia (Esc volta)."""
        if self.show_ is None or self._window is not None:
            return
        self._window = _FullScreen(self)
        self._window.showFullScreen()

    # -- exportação ----------------------------------------------------------- #
    def save_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Salvar quadro", "voo_simulado.png", "Imagem (*.png)")
        if path:
            self.canvas.render(QSize(1920, 1080)).save(path)

    def export_video(self) -> None:
        """Vídeo 1080p do capítulo atual ou do voo inteiro, na velocidade escolhida."""
        self.pause()
        if shutil.which("ffmpeg") is None:
            QMessageBox.information(self, "Exportar vídeo", "O ffmpeg não foi encontrado no PATH. Instale-o "
                                    "(winget install ffmpeg) e abra o programa de novo.")
            return
        k, _ = self.show_.locate(self.line.value() / RATE)
        box = QMessageBox(QMessageBox.Question, "Exportar vídeo", "O que exportar em 1080p, 30 quadros por segundo?",
                          QMessageBox.NoButton, self)
        one = box.addButton(f"Capítulo: {self.show_.chapters[k].label}", QMessageBox.AcceptRole)
        every = box.addButton("Voo inteiro", QMessageBox.AcceptRole)
        box.addButton("Cancelar", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() not in (one, every):
            return
        path, _ = QFileDialog.getSaveFileName(self, "Exportar vídeo", "voo_simulado.mp4", "Vídeo (*.mp4)")
        if not path:
            return
        s = self.show_.starts()[k] if box.clickedButton() is one else 0.0
        e = s + self.show_.chapters[k].duration if box.clickedButton() is one else self.show_.duration
        dlg = QProgressDialog("Desenhando os quadros…", "Cancelar", 0, 100, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)

        def progress(i, n):
            dlg.setValue(int(100 * i / n))
            return not dlg.wasCanceled()

        try:
            done = export_mp4(self.canvas, Path(path), s, e, float(self.speed.currentData()), progress)
        except Exception as exc:  # noqa: BLE001
            dlg.close()
            QMessageBox.warning(self, "Exportar vídeo", f"Não foi possível gravar o vídeo: {exc}")
            return
        dlg.close()
        self.canvas.seek(self.line.value() / RATE)
        if done:
            self.info.setText(f"  vídeo salvo em {path}")


class _FullScreen(QWidget):
    def __init__(self, player: FlightPlayer) -> None:
        super().__init__(None, Qt.Window)
        self.player = player
        self.setWindowTitle("Voo simulado")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(player.canvas, 1)
        lay.addWidget(player.line)
        player.canvas.setFocus()

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() in (Qt.Key_Escape, Qt.Key_F11):
            self.close()
        else:
            self.player.keyPressEvent(e)

    def closeEvent(self, e) -> None:  # noqa: N802
        lay = self.player.layout()
        lay.insertWidget(0, self.player.canvas, 1)
        lay.insertWidget(1, self.player.line)
        self.player._window = None
        super().closeEvent(e)


def export_mp4(canvas: FlightCanvas, path: Path, start: float, end: float, speed: float = 1.0,
               progress=lambda _i, _n: True, size: Tuple[int, int] = (1920, 1080), fps: int = 30) -> bool:
    """Grava ``[start, end]`` em H.264 pelo ffmpeg. Devolve falso se cancelado."""
    w, h = size
    n = max(int(round((end - start) / speed * fps)), 1)
    tmp = path.with_name(path.stem + "_parcial.mp4")
    flags = {"creationflags": 0x08000000} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}", "-r",
                             str(fps), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt",
                             "yuv420p", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE,
                            stderr=subprocess.PIPE, **flags)
    keep = canvas.time
    ok = True
    try:
        for i in range(n):
            canvas.time = min(start + i * speed / fps, end - 1e-6)
            proc.stdin.write(bytes(canvas.render(QSize(w, h)).constBits()))
            if not progress(i + 1, n):
                ok = False
                break
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        if proc.wait() != 0 and ok:
            raise RuntimeError(err.strip()[:300] or "ffmpeg falhou")
    finally:
        canvas.time = keep
        if proc.poll() is None:
            proc.kill()
    if ok:
        tmp.replace(path)
    else:
        tmp.unlink(missing_ok=True)
    return ok
