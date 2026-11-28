"""Medidas de forma e contraste para o ensaio piloto, com lado maior de 1280 px."""

import cv2
import numpy as np

from experiments.labeling.make_pilot_sheets import detect_paper_roi_discs


RING_NAMES = tuple(f"{color}_{measure}_{radius}" for color in ("red", "yellow")
                   for measure in ("contrast", "fraction") for radius in (5, 9, 17))
END_FIELDS = ("root4", "root8", "root14", "ridge3", "ridge6", "light4", "light7",
              "light10", "yellow4", "yellow7", "yellow10", "ridge_tip", "contrast_tip",
              "blue_tip", "green_tip", "red_tip", "contrast_shaft", "ridge_shaft",
              "texture", "tip_dark") + RING_NAMES


def bilateral_ridge(smooth):
    """Resposta positiva quando uma linha clara tem duas margens mais escuras."""
    ridge = np.zeros_like(smooth)
    padded = cv2.copyMakeBorder(smooth, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    h, w = smooth.shape
    for angle in np.arange(8) * np.pi / 8:
        for offset in (4, 7):
            dx, dy = np.rint(offset * np.array([np.cos(angle), np.sin(angle)])).astype(int)
            flank1 = padded[8+dy:8+dy+h, 8+dx:8+dx+w]
            flank2 = padded[8-dy:8-dy+h, 8-dx:8-dx+w]
            ridge = np.maximum(ridge, smooth - np.maximum(flank1, flank2))
    return cv2.GaussianBlur(ridge, (0, 0), 1)


def attached_regions(mask, contact):
    _, labels = cv2.connectedComponents(mask.astype(np.uint8))
    for label in np.unique(labels[contact & mask]):
        region = labels == label
        if region.sum() >= 6:
            yield region


def measure_attachment(radius, zone, contrast, ridge, width, end):
    for threshold in (4, 8, 14):
        regions = attached_regions(zone & (contrast >= threshold), radius <= max(6, width))
        end[f"root{threshold}"] = max((radius[r].max() for r in regions), default=0)
    for threshold in (3, 6):
        mask = zone & (contrast >= 2) & (ridge >= threshold)
        regions = attached_regions(mask, radius <= max(9, width + 3))
        end[f"ridge{threshold}"] = max(
            (np.percentile(ridge[r], 80) * min(1, radius[r].max() / 12) for r in regions),
            default=0)


def measure_rays(tip, axis, smooth, color, end):
    """Amostra 25 raios de 15 px e compara cada um com seus dois flancos."""
    angles = np.linspace(-2.15, 2.15, 25) + np.arctan2(axis[1], axis[0])
    along = np.column_stack((np.cos(angles), np.sin(angles)))
    normal = along[:, ::-1] * [-1, 1]
    points = tip + along[:, None, :] * np.arange(1, 16, dtype=np.float32)[None, :, None]
    yellow = color[:, :, 1].astype(np.float32) - color[:, :, 0]
    for name, channel in (("light", smooth), ("yellow", cv2.GaussianBlur(yellow, (0, 0), 1.2))):
        profiles = []
        for shift in (0, -5, 5):
            grid = (points + shift * normal[:, None, :]).astype(np.float32)
            profiles.append(cv2.remap(channel, grid, None, cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE))
        signal = profiles[0] - np.maximum(profiles[1], profiles[2])
        for length, section in ((4, slice(2, 6)), (7, slice(3, 10)), (10, slice(5, 15))):
            end[f"{name}{length}"] = max(0, np.median(signal[:, section], axis=1).max())


def measure_local_color(color, radius, outside, surround, adjacent, end):
    red = color[:, :, 2].astype(np.float32)
    blue = color[:, :, 0].astype(np.float32)
    for name, channel in (("red", red), ("yellow", red - blue)):
        channel = cv2.GaussianBlur(channel, (0, 0), 1)
        background = np.median(channel[surround])
        spread = np.median(abs(channel[surround] - background))
        for lo, hi in ((1, 5), (4, 9), (8, 17)):
            pixels = channel[(radius >= lo) & (radius <= hi) & outside]
            if pixels.size:
                end[f"{name}_contrast_{hi}"] = (np.percentile(pixels, 85)-background)/(2+spread)
                end[f"{name}_fraction_{hi}"] = np.mean(pixels > background + 2*spread + 3)
    for name, channel in zip(("blue_tip", "green_tip", "red_tip"), cv2.split(color)):
        channel = cv2.GaussianBlur(channel.astype(np.float32), (0, 0), 1)
        mid, upper = np.percentile(channel[surround], [50, 85])
        end[name] = max(0, (np.percentile(channel[adjacent], 93) - mid) / (3 + upper - mid))


def root_scores(gray, contour, center, axis, projections, width, image):
    x, y, w, h = cv2.boundingRect(contour)
    left, top = max(0, x-35), max(0, y-35)
    patch = gray[top:y+h+35, left:x+w+35].astype(np.float32)
    color = image[top:y+h+35, left:x+w+35]
    local = contour - np.array([left, top], np.int32)
    body = np.zeros(patch.shape, np.uint8)
    cv2.drawContours(body, [local], -1, 1, -1)
    # Excluir o corpo da média local evita um halo claro artificial.
    valid = (cv2.dilate(body, np.ones((5, 5), np.uint8)) == 0).astype(np.float32)
    smooth = cv2.GaussianBlur(patch, (0, 0), 1.2)
    background = cv2.GaussianBlur(patch * valid, (0, 0), 8) / np.maximum(
        cv2.GaussianBlur(valid, (0, 0), 8), .001)
    contrast = smooth - background
    ridge = bilateral_ridge(smooth)
    yy, xx = np.indices(patch.shape)
    cx, cy = xx-center[0]+left, yy-center[1]+top
    shaft = abs(cx*axis[0] + cy*axis[1]) < .35 * np.ptp(projections)
    band = shaft & (abs(cx*axis[1] - cy*axis[0]) < width+5) & (body == 0)
    boundary = local.reshape(-1, 2)
    positions = (boundary + [left, top] - center) @ axis
    ends = []
    for extent, direction in ((projections.min(), -1), (projections.max(), 1)):
        tip = boundary[abs(positions - extent) <= 2.5].mean(axis=0)
        dx, dy = xx-tip[0], yy-tip[1]
        radius = np.hypot(dx, dy)
        outward = direction * (dx*axis[0] + dy*axis[1])
        zone = (body == 0) & (radius <= 30) & (outward >= -max(4, width))
        end = dict.fromkeys(END_FIELDS, 0.)
        ends.append(end)
        measure_attachment(radius, zone, contrast, ridge, width, end)
        measure_rays(tip, direction*axis, smooth, color, end)
        surround = (radius >= 13) & (radius <= 32) & (valid > 0)
        outside = (outward >= -2) & (body == 0)
        adjacent = (radius <= 9) & (radius >= 2) & outside
        if surround.sum() < 12 or not adjacent.any():
            continue
        end["texture"] = np.percentile(contrast[surround], 90)-np.percentile(contrast[surround], 10)
        end["tip_dark"] = np.mean(contrast[adjacent] < -8)
        end["ridge_tip"] = np.percentile(ridge[adjacent], 90)/(1.5+np.percentile(ridge[surround], 86))
        end["contrast_tip"] = max(0, np.percentile(contrast[adjacent], 90)/(2+np.std(contrast[surround])))
        measure_local_color(color, radius, outside, surround, adjacent, end)
        if band.any():
            for name, signal in (("contrast_shaft", contrast), ("ridge_shaft", ridge)):
                end[name] = max(0, np.percentile(signal[adjacent], 90) /
                                (2+max(0, np.percentile(signal[band], 90))))
    return ends



def measure_candidates(image, roi_mask=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    roi = roi_mask if roi_mask is not None else detect_paper_roi_discs(image)[0]
    smooth = cv2.GaussianBlur(gray, (51,51), 0)
    delta = smooth.astype(np.int16) - gray
    mask = ((delta > 35) & (gray < 145) & (roi > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 12 <= area <= 6500:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        local = np.zeros((h,w), np.uint8)
        cv2.drawContours(local, [contour - [x,y]], -1, 1, -1)
        yy, xx = np.nonzero(local)
        points = np.column_stack((xx+x, yy+y))
        center = points.mean(axis=0)
        _, axes = np.linalg.eigh(np.cov(points.T))
        axis = axes[:,1]
        projections = (points-center) @ axis
        length = projections.max()-projections.min()+1
        width = len(points)/length
        darkness = np.percentile(delta[yy+y, xx+x], 80)
        bgr = np.median(image[yy+y, xx+x], axis=0)
        normal = axes[:,0]
        flanks = []
        # Mede as duas margens do terço central do núcleo.
        for sign in (-1,1):
            sample = center + np.linspace(-.19,.19,9)[:,None]*length*axis + sign*(width+5)*normal
            xs,ys = np.rint(sample).astype(int).T
            flanks.append(np.median(gray[ys.clip(0,gray.shape[0]-1),xs.clip(0,gray.shape[1]-1)]))
        core_gray = np.median(gray[yy+y,xx+x])
        ends = root_scores(gray, contour, center, axis, projections, width, image)
        candidates.append(dict(x=float(center[0]), y=float(center[1]), area=area,
                               length=length, width=width, aspect=length/width,
                               dark=darkness, brown=bgr[2]-bgr[0],
                               solidity=area/cv2.contourArea(cv2.convexHull(contour)),
                               edge=min(x,y,gray.shape[1]-x-w,gray.shape[0]-y-h),
                               bilateral=min(flanks)-core_gray, asymmetry=abs(flanks[1]-flanks[0]),
                               core_gray=core_gray, red_green=bgr[2]-bgr[1],
                               axis_x=axis[0],axis_y=axis[1],
                               ends=ends))
    return candidates


def measure_clean_radicle(image, groups, roi_mask=None):
    """Diferencia a radícula do fundo local (crista bilateral em cinza+azul com
    flancos livres de aristas escuras) e separa a semente escura da radícula clara
    (I_radicula > I_semente + 30 com protrusão radial >= 4.2 px).
    """
    if not groups:
        return
    roi = roi_mask if roi_mask is not None else detect_paper_roi_discs(image)[0]
    pad = 48
    im_pad = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    roi_pad = cv2.copyMakeBorder(roi, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for group in groups:
        cx_i, cy_i = int(round(group["x"])) + pad, int(round(group["y"])) + pad
        bgr = im_pad[cy_i - pad:cy_i + pad, cx_i - pad:cx_i + pad]
        patch_roi = roi_pad[cy_i - pad:cy_i + pad, cx_i - pad:cx_i + pad]
        if bgr.shape[:2] != (96, 96):
            group["clean_radicle"] = 0.0
            group["radicle_points"] = []
            continue

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        blue = bgr[..., 0].astype(np.float32)
        bg51 = cv2.GaussianBlur(gray, (51, 51), 0)
        delta = bg51 - gray
        mask = ((delta > 35) & (gray < 145) & (patch_roi > 0)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            group["clean_radicle"] = 0.0
            group["radicle_points"] = []
            continue

        cnt = min(cnts, key=lambda c: abs(cv2.pointPolygonTest(c, (48.0, 48.0), True)))
        body = np.zeros((96, 96), np.uint8)
        cv2.drawContours(body, [cnt], -1, 1, -1)
        yy, xx = np.nonzero(body)
        if len(xx) < 10:
            group["clean_radicle"] = 0.0
            group["radicle_points"] = []
            continue

        pts = np.column_stack((xx, yy)).astype(np.float32)
        ctr = pts.mean(axis=0)
        _, axes = np.linalg.eigh(np.cov(pts.T))
        axis = axes[:, 1]
        projs = (pts - ctr) @ axis
        core_gray = float(np.median(gray[yy, xx]))
        dist_b = cv2.distanceTransform((body == 0).astype(np.uint8), cv2.DIST_L2, 3)

        roi_safe = cv2.erode(patch_roi, k15)
        if (roi_safe > 0).sum() < 80:
            roi_safe = patch_roi

        true_awn = (body == 0) & (gray <= core_gray + 40.0)
        awn_halo = cv2.dilate(true_awn.astype(np.uint8), k3) > 0
        non_dark = (dist_b >= 2.0) & (~awn_halo) & (gray > core_gray + 30.0) & (delta < 25.0) & (roi_safe > 0)
        if non_dark.sum() < 15:
            non_dark = (dist_b >= 2.0) & (gray > core_gray + 30.0) & (delta < 25.0) & (patch_roi > 0)
        w_nd = non_dark.astype(np.float32)
        local_halo_g = cv2.GaussianBlur(gray * w_nd, (0, 0), 4.0) / np.maximum(cv2.GaussianBlur(w_nd, (0, 0), 4.0), 1e-3)
        local_halo_b = cv2.GaussianBlur(blue * w_nd, (0, 0), 4.0) / np.maximum(cv2.GaussianBlur(w_nd, (0, 0), 4.0), 1e-3)

        # Preenche o interior da semente com o halo local para separar semente e radícula sem sangramento escuro
        g_inp = cv2.GaussianBlur(np.where(body > 0, local_halo_g, gray), (0, 0), 0.75)
        b_inp = cv2.GaussianBlur(np.where(body > 0, local_halo_b, blue), (0, 0), 0.75)

        valid_flank = (
            (body > 0)
            | ((~awn_halo) & (gray > core_gray + 32.0) & (g_inp > local_halo_g - 12.0) & (b_inp > local_halo_b - 14.0))
        ) & (roi_safe > 0)
        vf_pad = cv2.copyMakeBorder(valid_flank.astype(np.uint8), 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0)
        gp_pad = cv2.copyMakeBorder(g_inp, 6, 6, 6, 6, cv2.BORDER_REPLICATE)
        bp_pad = cv2.copyMakeBorder(b_inp, 6, 6, 6, 6, cv2.BORDER_REPLICATE)

        r_clean = np.zeros((96, 96), np.float32)
        for ang in np.arange(12) * np.pi / 12:
            for off in (2.8, 4.2):
                dx, dy = int(round(off * np.cos(ang))), int(round(off * np.sin(ang)))
                both_paper = (
                    (vf_pad[6 + dy:6 + dy + 96, 6 + dx:6 + dx + 96] > 0)
                    & (vf_pad[6 - dy:6 - dy + 96, 6 - dx:6 - dx + 96] > 0)
                )
                fg1 = gp_pad[6 + dy:6 + dy + 96, 6 + dx:6 + dx + 96]
                fg2 = gp_pad[6 - dy:6 - dy + 96, 6 - dx:6 - dx + 96]
                fb1 = bp_pad[6 + dy:6 + dy + 96, 6 + dx:6 + dx + 96]
                fb2 = bp_pad[6 - dy:6 - dy + 96, 6 - dx:6 - dx + 96]
                rg = g_inp - np.maximum(fg1, fg2)
                rb = b_inp - np.maximum(fb1, fb2)
                rc = np.where(both_paper & (rb > 0.8), 0.65 * rg + 0.35 * rb, 0.0)
                r_clean = np.maximum(r_clean, rc)

        r_clean[(dist_b < 1.4) | (~valid_flank) | (roi_safe == 0)] = 0.0
        py, px = np.indices((96, 96))
        proj_px = (px - ctr[0]) * axis[0] + (py - ctr[1]) * axis[1]
        shaft_m = (np.abs(proj_px) < 0.25 * np.ptp(projs)) & (dist_b >= 1.8) & (dist_b <= 7.0) & (roi_safe > 0)
        shaft_r92 = float(np.percentile(r_clean[shaft_m], 92)) if shaft_m.sum() >= 6 else 0.0

        best_score = 0.0
        best_reg = None
        for ext, direc in ((projs.min(), -1.0), (projs.max(), 1.0)):
            tip = pts[np.abs(projs - ext) <= 2.5].mean(axis=0)
            rad = np.hypot(px - tip[0], py - tip[1])
            surr = (rad >= 11) & (rad <= 26) & non_dark
            noise92 = float(np.percentile(r_clean[surr], 92)) if surr.sum() >= 12 else 2.0
            droplet_frac = float(np.mean(r_clean[surr] > 3.5)) if surr.sum() >= 12 else 0.0
            floor = max(2.2, 1.25 * max(noise92, shaft_r92))

            p_zone = (body == 0) & (dist_b <= 24.0) & (direc * proj_px >= 0.18 * np.ptp(projs)) & (rad <= 26.0) & (roi_safe > 0)
            cand_m = p_zone & (r_clean >= floor)
            _, clab = cv2.connectedComponents(cand_m.astype(np.uint8))
            p_touch = (dist_b <= 3.8) & (rad <= max(9.0, 0.30 * np.ptp(projs))) & cand_m
            for lid in np.unique(clab[p_touch]):
                if lid == 0:
                    continue
                reg = clab == lid
                if reg.sum() < 5:
                    continue
                if cv2.distanceTransform(reg.astype(np.uint8), cv2.DIST_L2, 3).max() > 4.6:
                    continue
                ext_d = float(dist_b[reg].max())
                if ext_d < 4.2:
                    continue
                snr = float(np.percentile(r_clean[reg], 85) / (1.8 + max(noise92, shaft_r92)))
                if droplet_frac > 0.06:
                    snr *= 0.4
                sc = snr * np.log1p(ext_d)
                if sc > best_score:
                    best_score = sc
                    best_reg = reg

        group["clean_radicle"] = round(float(best_score), 4)
        if best_reg is not None:
            ry_p, rx_p = np.nonzero(best_reg)
            ox = rx_p + (cx_i - pad) - pad
            oy = ry_p + (cy_i - pad) - pad
            group["radicle_points"] = np.column_stack((ox, oy)).tolist()
        else:
            group["radicle_points"] = []
