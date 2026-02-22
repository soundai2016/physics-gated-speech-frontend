import numpy as np
import pandas as pd
import scipy.signal as signal
import scipy.stats as stats
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import matplotlib.font_manager as fm
from config import set_ieee_style, save_fig, mm2inch, IEEE_COLORS, VAD_MAP, EMO_ICONS, TABLES_DIR, PAGE_WIDTH_MM

AVAILABLE_FONTS = [f.name for f in fm.fontManager.ttflist]
EMOJI_FONT = next((font for font in ['Segoe UI Symbol', 'Segoe UI Emoji', 'Apple Color Emoji', 'DejaVu Sans']
                   if font in AVAILABLE_FONTS), 'sans-serif')

def _plot_rigorous_stft_spectrogram(ax, title, is_noisy):
    sr = 16000
    t = np.linspace(0, 3, 3 * sr)
    f0 = 150 + 30 * np.sin(2 * np.pi * 1.5 * t)
    excitation = sum((1.0 / (k ** 1.2)) * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 15))
    y = excitation * np.clip(np.sin(2 * np.pi * 1.2 * t) + 0.5, 0, 1)
    if is_noisy:
        y += 0.8 * np.random.randn(len(y))
    f, t_stft, Zxx = signal.stft(y, fs=sr, nperseg=512, noverlap=352)
    S_db = 10 * np.log10(np.abs(Zxx)**2 + 1e-10)
    S_db = np.clip(S_db, np.max(S_db) - 80, None)
    img = ax.imshow(S_db, aspect='auto', origin='lower', cmap='inferno', extent=[0, 3, 0, sr/2])
    ax.set(xlabel='Time (s)', ylabel='Frequency (Hz)', title=title)
    return img

def plot_architecture():
    set_ieee_style()

    # NOTE: Layout engine disabled for absolute positioning fine-tuning in Panel (a)
    fig = plt.figure(figsize=(mm2inch(PAGE_WIDTH_MM), mm2inch(218)))
    fig.set_layout_engine(None)
    fig.patch.set_facecolor('white')
    fig.patch.set_alpha(1.0)

    gs = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.55, 1.0, 1.25],
        hspace=0.35,
        left=0.10, right=0.985, top=0.970, bottom=0.06
    )

    # ---------------- Panel (a): processing pipeline ----------------
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_axis_off()
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)

    ax_a.text(
        0.0, 1.0, "(a) Processing pipeline",
        transform=ax_a.transAxes, ha='left', va='top',
        fontsize=10, fontweight='bold'
    )

    def _add_box(cx, cy, w, h, fc, ec, lw=1.2, rounding=0.02, pad=0.010, z=3):
        patch = patches.FancyBboxPatch(
            (cx - w/2, cy - h/2), w, h,
            boxstyle=f"round,pad={pad},rounding_size={rounding}",
            transform=ax_a.transAxes,
            ec=ec, fc=fc, lw=lw, zorder=z
        )
        ax_a.add_patch(patch)

        x0 = cx - w/2 - pad
        x1 = cx + w/2 + pad
        y0 = cy - h/2 - pad
        y1 = cy + h/2 + pad
        return {
            'patch': patch,
            'cx': cx, 'cy': cy, 'w': w, 'h': h,
            'pad': pad,
            'x0': x0, 'x1': x1,
            'y0': y0, 'y1': y1
        }

    def _label(box, text, where='center', fontsize=7, weight=None, color='#1A1A1A', linespacing=1.2):
        m = 0.018
        if where == 'center':
            x, y, va = box['cx'], box['cy'], 'center'
        elif where == 'top':
            x, y, va = box['cx'], box['y1'] - m, 'top'
        elif where == 'bottom':
            x, y, va = box['cx'], box['y0'] + m, 'bottom'
        else:
            x, y, va = box['cx'], box['cy'], 'center'
        ax_a.text(
            x, y, text,
            transform=ax_a.transAxes,
            ha='center', va=va,
            fontsize=fontsize, fontweight=weight,
            color=color, linespacing=linespacing, zorder=box['patch'].get_zorder() + 2
        )

    def _group(x0, y0, w, h, label):
        grp = patches.FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle="round,pad=0.006,rounding_size=0.018",
            transform=ax_a.transAxes,
            fc='none', ec='#9E9E9E', lw=0.9, linestyle='--',
            alpha=0.65, zorder=30
        )
        ax_a.add_patch(grp)
        ax_a.text(
            x0 + 0.012, y0 + h - 0.010, label,
            transform=ax_a.transAxes,
            ha='left', va='top',
            fontsize=7, color='#4D4D4D', zorder=20,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.6, alpha=0.85)
        )
        return grp

    def _arrow(p1, p2, color, lw=1.15, ls='-', rad=0.0, alpha=1.0, zorder=2):
        ax_a.annotate(
            '',
            xy=p2, xytext=p1,
            xycoords=ax_a.transAxes, textcoords=ax_a.transAxes,
            arrowprops=dict(
                arrowstyle='->', color=color, lw=lw, linestyle=ls, alpha=alpha,
                connectionstyle=f"arc3,rad={rad}"
            ),
            zorder=zorder
        )

    def _draw_tfm_icon(box, kind='stft', seed=0, *, y0=None, y1=None):
        rng = np.random.default_rng(seed)
        pad_x, pad_y = 0.015, 0.018
        x0 = box['x0'] + pad_x
        x1 = box['x1'] - pad_x

        inner_y0 = box['y0'] + pad_y
        inner_y1 = box['y1'] - pad_y
        y0 = inner_y0 if y0 is None else y0
        y1 = (inner_y0 + 0.10) if y1 is None else y1

        y0 = np.clip(y0, inner_y0, inner_y1)
        y1 = np.clip(y1, inner_y0, inner_y1)
        if y1 <= y0:
            y1 = min(inner_y1, y0 + 0.06)

        n_t, n_f = (6, 4) if kind == 'stft' else (6, 4)
        w = (x1 - x0) / n_t
        h = (y1 - y0) / n_f

        if kind == 'stft':
            vals = rng.uniform(0.15, 1.0, size=(n_f, n_t))
            cmap = plt.cm.inferno
        else:
            vals = rng.uniform(0.0, 1.0, size=(n_f, n_t))
            vals = (vals > 0.55).astype(float) * 0.85 + 0.10
            cmap = plt.cm.Blues

        for fi in range(n_f):
            for ti in range(n_t):
                c = cmap(vals[fi, ti])
                rect = patches.Rectangle(
                    (x0 + ti * w, y0 + fi * h), w * 0.92, h * 0.92,
                    transform=ax_a.transAxes,
                    facecolor=c, edgecolor='none', zorder=box['patch'].get_zorder() + 1,
                    clip_on=True
                )
                rect.set_clip_path(box['patch'])
                ax_a.add_patch(rect)

    def _draw_backbone_stack(box):
        pad_x = 0.012
        y0 = box['y0'] + 0.03
        y1 = box['y1'] - 0.09
        x0 = box['x0'] + pad_x
        x1 = box['x1'] - pad_x

        labels = ["Conv\nEnc.", "TCN\nStream", "Proj.\n+Norm"]
        n = len(labels)
        gap = 0.024
        bw = (x1 - x0 - gap * (n - 1)) / n
        bh = y1 - y0

        layer_boxes = []
        for i, lab in enumerate(labels):
            xi = x0 + i * (bw + gap)
            r = patches.FancyBboxPatch(
                (xi, y0), bw, bh,
                boxstyle="round,pad=0.005,rounding_size=0.01",
                transform=ax_a.transAxes,
                fc='white', ec='#7E2F8E', lw=0.9,
                zorder=box['patch'].get_zorder() + 1,
                clip_on=True
            )
            r.set_clip_path(box['patch'])
            ax_a.add_patch(r)
            ax_a.text(
                xi + bw/2, y0 + bh/2, lab,
                transform=ax_a.transAxes,
                ha='center', va='center',
                fontsize=6, color='#4D4D4D', linespacing=1.1,
                zorder=box['patch'].get_zorder() + 2,
                clip_on=True
            )
            layer_boxes.append((xi, y0, bw, bh))

        gap = 0.024
        arrow_z = box['patch'].get_zorder() + 3
        margin = 0.004
        for i in range(n - 1):
            x_start = layer_boxes[i][0] + layer_boxes[i][2] + margin
            x_end   = layer_boxes[i+1][0] - margin
            y_mid = y0 + bh/2
            _arrow((x_start, y_mid), (x_end, y_mid),
                '#7E2F8E', lw=0.9, alpha=0.90, zorder=arrow_z)

    def _text_along_segment(p1, p2, text, *, t=0.55, offset=0.018, fontsize=7, zorder=10):
        x1, y1 = p1
        x2, y2 = p2
        dx, dy = (x2 - x1), (y2 - y1)
        ang = np.degrees(np.arctan2(dy, dx))
        if ang > 90:
            ang -= 180
        if ang < -90:
            ang += 180

        xm = x1 + t * dx
        ym = y1 + t * dy
        norm = np.hypot(dx, dy) + 1e-9
        nx, ny = (-dy / norm), (dx / norm)
        xm += offset * nx
        ym += offset * ny

        ax_a.text(
            xm, ym, text,
            transform=ax_a.transAxes,
            fontsize=fontsize,
            rotation=ang,
            rotation_mode='anchor',
            ha='center', va='center',
            color='#4D4D4D',
            bbox=dict(facecolor='white', edgecolor='none', pad=0.35, alpha=0.90),
            zorder=zorder
        )

    # ---------------- Panel (a) layout parameters ----------------
    y_main = 0.50
    y_top = 0.805
    y_bot = 0.110

    x_mic = 0.070
    x_stft = 0.250
    x_gate = 0.450
    x_backbone = 0.660  
    x_adapt    = 0.810
    x_head     = 0.920

    _group(0.150, 0.035, 0.40, 0.865, "Physics cues (online)")
    _group(0.770, 0.035, 0.220, 0.865, "Task heads & Adapters")

    mic = _add_box(x_mic, y_main, 0.11, 0.20, '#E6F0FA', '#0072BD', pad=0.010)
    _label(mic, "Microphone\n$y(t)$", where='center')

    stft = _add_box(x_stft, y_main, 0.14, 0.27, '#F1F8E9', '#77AC30', pad=0.010)
    _label(stft, "Causal STFT\n$\\mathcal{X}(T,F)$", where='top')
    _draw_tfm_icon(stft, kind='stft', seed=1, y0=stft['y0'] + 0.040, y1=stft['y1'] - 0.125)

    gate = _add_box(x_gate, y_main, 0.16, 0.33, '#FFF8E1', '#EDB120', pad=0.010)
    _label(gate, "Physics gate $g_{t,f}$\n+ Fusion $\\Phi$", where='top')
    _draw_tfm_icon(gate, kind='mask', seed=2, y0=gate['y0'] + 0.040, y1=gate['cy'] + 0.030)

    ax_a.text(
        gate['cx'], gate['cy'] + 0.060, r'$\mathbf{H}^{(\ell+1)}\!\!=\!\mathbf{H}^{(\ell)}\!\!+g\!\odot\!\mathbf{m}$',
        transform=ax_a.transAxes, ha='center', va='center',
        fontsize=6.5, color='#4D4D4D', zorder=gate['patch'].get_zorder() + 3
    )

    backbone = _add_box(x_backbone, y_main, 0.17, 0.44, '#F3E5F5', '#7E2F8E', pad=0.008)
    _label(backbone, "Shared streaming\nbackbone $\\Theta$", where='top', fontsize=6.6, linespacing=1.05)
    _draw_backbone_stack(backbone)

    head_w, head_h = 0.11, 0.105
    head_targets = []
    head_offsets = [0.225, 0.075, -0.075, -0.225]

    se = _add_box(x_head, y_main + head_offsets[0], head_w, head_h, '#E0F7FA', '#4DBEEE', pad=0.008)
    _label(se, "Speech enh.\n$\\hat{S}(T,F)$", where='center')
    head_targets.append(se)

    asr = _add_box(x_head, y_main + head_offsets[1], head_w, head_h, '#FBE9E7', '#D95319', pad=0.008)
    _label(asr, "Streaming ASR\nCTC $P(W|Y)$", where='center')
    head_targets.append(asr)

    evt = _add_box(x_head, y_main + head_offsets[2], head_w, head_h, '#FFF3E0', '#EDB120', pad=0.008)
    _label(evt, "Acoustic events\n$p_{e}(t)$", where='center')
    head_targets.append(evt)

    aff = _add_box(x_head, y_main + head_offsets[3], head_w, head_h, '#FFEBEE', '#A2142F', pad=0.008)
    _label(aff, "Affect / emotion\n$\\mathcal{E}_{V,A,D}$", where='center')
    head_targets.append(aff)

    adapters = []
    adapt_labels = ["enh", "rec", "evt", "aff"]
    for i, dy in enumerate(head_offsets):
        ad = _add_box(x_adapt, y_main + dy, 0.035, 0.05, '#FAFAFA', '#9E9E9E', lw=0.9, rounding=0.01, pad=0.006)
        _label(ad, "$A_{" + adapt_labels[i] + "}$", fontsize=6)
        adapters.append(ad)

    ref = _add_box(x_mic, y_bot, 0.11, 0.12, '#E6F0FA', '#0072BD', lw=1.0, pad=0.010)
    _label(ref, "Far-end ref.\n$x(t)$", where='center')

    coh = _add_box(x_stft + 0.055, y_bot, 0.12, 0.12, '#FAFAFA', '#7F7F7F', lw=1.0, pad=0.008)
    _label(coh, "Coherence\n$\\Gamma$", where='center')

    snr = _add_box(x_gate + 0.010, y_bot, 0.12, 0.12, '#FAFAFA', '#7F7F7F', lw=1.0, pad=0.008)
    _label(snr, "SNR proxy\n$\\rho$", where='center')

    delay = _add_box(x_gate, y_top, 0.12, 0.11, '#FAFAFA', '#7F7F7F', lw=1.0, pad=0.008)
    _label(delay, "Delay\n$\\delta$", where='center')

    _arrow((mic['x1'], mic['cy']), (stft['x0'], stft['cy']), '#0072BD')
    _arrow((stft['x1'], stft['cy']), (gate['x0'], gate['cy']), '#77AC30')
    _arrow((gate['x1'], gate['cy']), (backbone['x0'], backbone['cy']), '#EDB120')

    ax_a.text(
        (gate['x1'] + backbone['x0']) / 2, y_main + 0.040, r'$Z_{t,f}$',
        transform=ax_a.transAxes, ha='center', va='center',
        fontsize=7.0, color='#4D4D4D',
        bbox=dict(facecolor='white', edgecolor='none', pad=0.6, alpha=0.85)
    )

    for ad, h, dy in zip(adapters, head_targets, head_offsets):
        _arrow((backbone['x1'], backbone['cy'] + dy), (ad['x0'], ad['cy']), '#7E2F8E')
        _arrow((ad['x1'], ad['cy']), (h['x0'], h['cy']), h['patch'].get_edgecolor())

    _arrow((ref['x1'], ref['cy']), (coh['x0'], coh['cy']), '#7F7F7F', lw=1.0)
    _arrow((stft['cx'], stft['y0']), (coh['x0'] + 0.020, coh['y1']), '#7F7F7F', lw=1.0)
    _arrow((stft['x1'], stft['cy'] - 0.055), (snr['x0'], snr['cy']), '#7F7F7F', lw=1.0)

    concat_node = patches.Circle((gate['cx'], gate['y0'] - 0.060), radius=0.012,
                                 transform=ax_a.transAxes, fc='white', ec='#7F7F7F', lw=0.9, zorder=4)
    ax_a.add_patch(concat_node)
    ax_a.text(gate['cx'], gate['y0'] - 0.060, '+', transform=ax_a.transAxes,
              ha='center', va='center', fontsize=8, color='#4D4D4D', zorder=5)

    r = concat_node.radius
    _arrow((coh['x1'], coh['y1']),
        (concat_node.center[0] - r, concat_node.center[1]),
        '#7F7F7F', lw=1.0, rad=-0.22, zorder=6)

    _arrow((snr['cx'], snr['y1']),
        (concat_node.center[0] + r, concat_node.center[1]),
        '#7F7F7F', lw=1.0, rad=0.22, zorder=6)

    _arrow((concat_node.center[0], concat_node.center[1] + r),
        (gate['cx'], gate['y0']),
        '#7F7F7F', lw=1.0, zorder=6)

    safe_x = 0.990
    ax_a.plot([evt['x1'], safe_x, safe_x], [evt['cy'], evt['cy'], delay['cy']], color='#7F7F7F', lw=1.1, ls='--', zorder=2)
    _arrow((safe_x, delay['cy']), (delay['x1'], delay['cy']), '#7F7F7F', lw=1.1, ls='--')
    
    _text_along_segment((safe_x, delay['cy']), (delay['x1'], delay['cy']), r'$\tilde{p}_e(t)=p_e(t-\delta)$', t=0.75, offset=-0.015)
    _arrow((delay['cx'], delay['y0']), (gate['cx'], gate['y1']), '#7F7F7F', lw=1.1, ls='--')

    # ---------------- Panels (b,c): STFT examples ----------------
    gs1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.30)
    ax_b = fig.add_subplot(gs1[0])
    ax_c = fig.add_subplot(gs1[1])
    img_b = _plot_rigorous_stft_spectrogram(ax_b, '(b) Unprocessed STFT', True)
    img_c = _plot_rigorous_stft_spectrogram(ax_c, '(c) Enhanced STFT', False)
    ax_c.set_ylabel('')

    cbar = fig.colorbar(img_c, ax=[ax_b, ax_c], pad=0.03, aspect=30)
    cbar.set_label('Power (dB)', rotation=270, labelpad=12)

    # ---------------- Panels (d,e): affect diagnostics ----------------
    gs2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], width_ratios=[1, 2.2], wspace=0.38)

    ax_d = fig.add_subplot(gs2[0])
    labels = [k.capitalize() for k in VAD_MAP.keys()]
    y = np.arange(len(labels))
    unprocessed_vals = [0.35, 0.12, 0.15, 0.10, 0.08, 0.10, 0.10]
    proposed_vals = [0.05, 0.03, 0.04, 0.02, 0.03, 0.05, 0.78]

    width = 0.35
    ax_d.barh(y + width/2, unprocessed_vals, height=width, color=IEEE_COLORS[0], label='Unp.')
    ax_d.barh(y - width/2, proposed_vals, height=width, color=IEEE_COLORS[1], label='Prop.')

    ax_d.set(xlabel='Posterior $P(E|Y)$', title='(d) Emotion shift', yticks=y, yticklabels=labels)
    ax_d.legend(loc='upper right', fontsize=7, framealpha=0.9)
    ax_d.invert_yaxis()

    ax_e = fig.add_subplot(gs2[1])
    ax_e.set(
        xlim=(-1.1, 1.1), ylim=(-1.1, 1.1),
        xlabel=r'Valence $\mathcal{V}$', ylabel=r'Arousal $\mathcal{A}$',
        title='(e) V-A affect manifold'
    )
    ax_e.axhline(0, color='gray', ls=':', lw=1)
    ax_e.axvline(0, color='gray', ls=':', lw=1)

    x_grid, y_grid = np.mgrid[-1.1:1.1:.01, -1.1:1.1:.01]
    pos = np.dstack((x_grid, y_grid))
    rv = stats.multivariate_normal([0.5, 0.3], [[0.1, 0.05], [0.05, 0.1]])
    ax_e.contourf(x_grid, y_grid, rv.pdf(pos), levels=5, cmap='Blues', alpha=0.30)

    abbr_map = {'happiness': 'Hap.', 'anger': 'Ang.', 'fear': 'Fear', 'sadness': 'Sad.', 'disgust': 'Disg.', 'surprise': 'Surp.', 'neutral': 'Neut.'}
    for i, (emo, coords) in enumerate(VAD_MAP.items()):
        c = IEEE_COLORS[i % len(IEEE_COLORS)]
        icon = EMO_ICONS[emo]
        ax_e.text(coords[0], coords[1], icon, fontsize=13, ha='center', va='center', zorder=5, fontfamily=EMOJI_FONT, color=c)
        ax_e.plot([], [], marker='none', ls='', label=f'{icon} {abbr_map[emo]}')

    ax_e.scatter([-0.15], [-0.15], c='black', marker='X', s=50, zorder=4)
    ax_e.scatter([0.82], [0.48], c=IEEE_COLORS[1], marker='*', s=100, zorder=4)
    ax_e.annotate('', xy=(0.82, 0.48), xytext=(-0.15, -0.15), arrowprops=dict(arrowstyle="->", color=IEEE_COLORS[1], ls='--', lw=1.2))

    ax_e.plot([], [], marker='none', ls='', label=r'✖ $\mu_0$ (Unp.)')
    ax_e.plot([], [], marker='none', ls='', label=r'★ $\mu_1$ (Prop.)')

    leg = ax_e.legend(loc='lower right', ncol=2, handlelength=0, handletextpad=0, prop={'family': EMOJI_FONT, 'size': 7})
    for i in range(len(VAD_MAP)):
        leg.get_texts()[i].set_color(IEEE_COLORS[i % len(IEEE_COLORS)])
    leg.get_texts()[-2].set_color('black')
    leg.get_texts()[-1].set_color(IEEE_COLORS[1])

    # ---------------- Final alignment pass ----------------
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bboxes = []
    for ax in [ax_b, ax_d]:
        bb = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        bboxes.append(bb)
    for ax in [ax_c, cbar.ax]:
        bb = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        bboxes.append(bb)

    x0 = min(bb.x0 for bb in bboxes)
    x1 = max(bb.x1 for bb in bboxes)

    bb_bc = []
    for ax in [ax_b, ax_c, cbar.ax]:
        bb = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        bb_bc.append(bb)
    y1_bc = max(bb.y1 for bb in bb_bc)
    target_gap = 0.010

    pos_a = ax_a.get_position()
    new_y0 = y1_bc + target_gap
    new_y0 = min(new_y0, pos_a.y0)  
    new_h = pos_a.y1 - new_y0
    ax_a.set_position([0.0, new_y0, 1.0, new_h])

    save_fig(fig, "Figure_1_Architecture_and_Evaluation")

def data_driven_enhancement_metrics():
    set_ieee_style()
    snrs = [-5, 0, 5, 10, 20]
    raw_data = {
        "Babble Noise": {"Proposed": [2.43, 3.02, 3.55, 3.91, 4.29], "Neural denoiser": [np.nan, 1.42, 1.8, 2.2, 2.8], "MMSE estimator": [np.nan, 1.35, 1.5, 1.7, 2.41], "No enhancement": [np.nan, 1.35, 1.45, 1.6, 2.4]},
        "Car Noise": {"Proposed": [2.44, 3.01, 3.52, 3.89, 4.27], "Neural denoiser": [np.nan, 1.6, 2.1, 2.5, 3.4], "MMSE estimator": [np.nan, 1.5, 1.8, 2.09, 2.9], "No enhancement": [np.nan, 1.3, 1.6, 1.9, 2.6]}
    }
    rows = [{"Noise": n, "Method": m, "SNR": s, "MOS_LQO": score}
            for n, methods in raw_data.items() for m, scores in methods.items() for s, score in zip(snrs, scores)]
    df = pd.DataFrame(rows).dropna(subset=['MOS_LQO'])
    df_positive_snr = df[df['SNR'] >= 0]
    df.to_csv(TABLES_DIR / "Table_6_Enhancement_Metrics.csv", index=False)

    avg_trend = df_positive_snr.groupby(['Method', 'SNR'])['MOS_LQO'].mean().unstack(level='Method')
    overall_perf = df_positive_snr.groupby('Method')['MOS_LQO'].mean().reindex(["Proposed", "Neural denoiser", "MMSE estimator", "No enhancement"])
    gains = overall_perf - overall_perf["No enhancement"]

    fig, axes = plt.subplots(2, 2, figsize=(mm2inch(PAGE_WIDTH_MM), mm2inch(140)), gridspec_kw={'hspace': 0.35, 'wspace': 0.25})
    m_colors = [IEEE_COLORS[1], IEEE_COLORS[0], IEEE_COLORS[4], '#7f7f7f']

    label_map = {"Proposed": "Prop.", "Neural denoiser": "ND", "MMSE estimator": "MMSE", "No enhancement": "No enh."}

    for i, m in enumerate(overall_perf.index):
        axes[0,0].plot([0,5,10,20], avg_trend.loc[[0,5,10,20], m], marker="o", color=m_colors[i], label=label_map[m])
    axes[0,0].set(title="(a) Performance vs. SNR", xlabel="SNR (dB)", ylabel="MOS-LQO", xticks=[0,5,10,20])
    axes[0,0].legend(loc='upper left', fontsize=6)

    bars = axes[0,1].bar(range(4), overall_perf.values, color=m_colors, width=0.6)
    axes[0,1].set(title="(b) Overall MOS-LQO", ylabel="Average MOS-LQO", xticks=range(4),
                  xticklabels=["Prop.", "ND", "MMSE", "No enh."], ylim=(0, 4.8))
    for b in bars: axes[0,1].text(b.get_x() + b.get_width()/2, b.get_height()+0.1, f"{b.get_height():.2f}", ha='center', fontsize=7)

    bars_c = axes[1,0].bar(range(3), gains.values[:3], color=m_colors[:3], width=0.5)
    axes[1,0].set(title="(c) MOS-LQO gain", ylabel="Improvement", xticks=range(3),
                  xticklabels=["Prop.", "ND", "MMSE"], ylim=(0, 2.5))
    for b in bars_c: axes[1,0].text(b.get_x() + b.get_width()/2, b.get_height()+0.05, f"{b.get_height():.2f}", ha='center', fontsize=7)

    for i, m in enumerate(overall_perf.index[:3]):
        axes[1,1].plot([0,5,10,20], avg_trend.loc[[0,5,10,20], m] - avg_trend.loc[[0,5,10,20], "No enhancement"],
                       marker="o", color=m_colors[i], label=label_map[m])
    axes[1,1].set(title="(d) Gain vs. SNR", xlabel="SNR (dB)", ylabel="Improvement", xticks=[0,5,10,20])
    axes[1,1].legend(loc='center right', fontsize=6)

    save_fig(fig, "Figure_2_Enhancement_Performance_Metrics")

if __name__ == "__main__":
    plot_architecture()
    data_driven_enhancement_metrics()