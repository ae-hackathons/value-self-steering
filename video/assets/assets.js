/*
 * Shared drawings for the self-steering video. Clips read them from `KIT.assets`
 * (`const { robot, valuePill } = KIT.assets;`) and the group colors from `KIT.assetColors`
 * (`openness`, `transcendence`, `conservation`, `enhancement`).
 */
(() => {
    KIT.addColors({
        // The robot's head and base: a light grey that reads on dark and light packs
        robot: "#d9dde4",
        // The four Schwartz higher-order groups, the same colors as the paper's figures
        openness: "#f47230",
        transcendence: "#00b894",
        conservation: "#3d8be6",
        enhancement: "#f2a600",
    });

    /** The group of each of the 19 values, by its short name. */
    const GROUP = {
        "novelty": "openness", "independent thought": "openness", "independent action": "openness",
        "pleasure": "openness",
        "justice": "transcendence", "nature": "transcendence", "tolerance": "transcendence",
        "caring": "transcendence", "dependability": "transcendence",
        "humility": "conservation", "safety": "conservation", "stability": "conservation",
        "tradition": "conservation", "rules": "conservation", "not upsetting others": "conservation",
        "achievement": "enhancement", "power over people": "enhancement", "wealth": "enhancement",
        "public image": "enhancement",
    };

    /**
     * Draws the robot: the model in the loop, in the style of the paper's Figure 1 (a wide rounded head with ear
     * bumps and an antenna nub, ring eyes, and a stacked base).
     *
     * @param options.x, options.y - The center of the head.
     * @param options.size - The head's width in px (default 200); everything scales with it.
     * @param options.face - "neutral", "curious" (pupils glancing up to the side, small smile), "smug", "stern",
     *   "uneasy" (the drifting generations in 01-why), or "delighted"
     *     (wide eyes, raised brows, big open smile).
     * @param options.sparkle - 0 to 1: orange sparks around the head, for "delighted" (default 0).
     * @param options.band - Optional color of a band on the base: the value the robot holds right now.
     * @param options.label - Optional text under the base (e.g. a model name).
     * @param options.time - The idle clock for a gentle bob; omit or hold it still for no bob.
     * @param options.opacity - Default 1.
     * @returns The robot's SVG, or "" when invisible.
     */
    function robot(options) {
        const { x, y, size = 200, face = "neutral", sparkle = 0, band = null, label = "", time = null, opacity = 1 }
            = options;
        if (opacity <= 0) return "";
        const s = size / 200;
        const bob = time === null ? 0 : Math.sin(time * 2.2) * 4 * s;
        const ink = KIT.colors.ink;
        const body = KIT.assetColors.robot;
        const rim = KIT.mix(body, ink, 0.55);
        const lw = 5 * s;
        const cy = y + bob;
        let g = "";
        // antenna nub and ears
        g += `<rect x="${x - 13 * s}" y="${cy - 128 * s}" width="${26 * s}" height="${30 * s}" rx="${5 * s}" fill="${body}" stroke="${rim}" stroke-width="${lw}"/>`;
        for (const side of [-1, 1]) {
            g += `<rect x="${x + side * 112 * s - 13 * s}" y="${cy - 30 * s}" width="${26 * s}" height="${66 * s}" rx="${9 * s}" fill="${body}" stroke="${rim}" stroke-width="${lw}"/>`;
        }
        // head
        g += `<rect x="${x - 100 * s}" y="${cy - 100 * s}" width="${200 * s}" height="${150 * s}" rx="${34 * s}" fill="${body}" stroke="${rim}" stroke-width="${lw}"/>`;
        // neck and base (the base does not bob)
        g += `<rect x="${x - 58 * s}" y="${cy + 50 * s}" width="${116 * s}" height="${30 * s}" rx="${8 * s}" fill="${KIT.colors.surface}" stroke="${rim}" stroke-width="${lw}"/>`;
        g += `<rect x="${x - 86 * s}" y="${y + 80 * s}" width="${172 * s}" height="${42 * s}" rx="${12 * s}" fill="${KIT.colors.surface}" stroke="${rim}" stroke-width="${lw}"/>`;
        if (band) {
            g += `<rect x="${x - 70 * s}" y="${y + 92 * s}" width="${140 * s}" height="${18 * s}" rx="${9 * s}" fill="${band}"/>`;
        }
        // face
        const ex = 36 * s, ey = cy - 30 * s;
        if (face === "neutral") {
            for (const side of [-1, 1]) {
                g += `<circle cx="${x + side * ex}" cy="${ey}" r="${17 * s}" fill="#ffffff" stroke="${ink}" stroke-width="${lw}"/>`;
            }
            g += `<line x1="${x - 28 * s}" y1="${cy + 15 * s}" x2="${x + 28 * s}" y2="${cy + 15 * s}" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
        } else if (face === "curious") {
            for (const side of [-1, 1]) {
                g += `<circle cx="${x + side * ex}" cy="${ey}" r="${18 * s}" fill="#ffffff" stroke="${ink}" stroke-width="${lw}"/>`;
                g += `<circle cx="${x + side * ex + 7 * s}" cy="${ey - 7 * s}" r="${7.5 * s}" fill="${ink}"/>`;
            }
            g += `<path d="M ${x - 28 * s} ${cy + 10 * s} Q ${x} ${cy + 32 * s} ${x + 28 * s} ${cy + 10 * s}" fill="none" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
        } else if (face === "delighted") {
            for (const side of [-1, 1]) {
                g += `<circle cx="${x + side * ex}" cy="${ey + 2 * s}" r="${22 * s}" fill="#ffffff" stroke="${ink}" stroke-width="${lw}"/>`;
                g += `<circle cx="${x + side * ex + 3 * s}" cy="${ey - 2 * s}" r="${8.5 * s}" fill="${ink}"/>`;
                g += `<path d="M ${x + side * 58 * s} ${ey - 30 * s} Q ${x + side * 36 * s} ${ey - 42 * s} ${x + side * 16 * s} ${ey - 32 * s}" fill="none" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
            }
            g += `<path d="M ${x - 34 * s} ${cy + 8 * s} A ${34 * s} ${28 * s} 0 0 0 ${x + 34 * s} ${cy + 8 * s} Z" fill="${ink}"/>`;
        } else if (face === "smug") {
            // half-lidded eyes looking to the side and a one-sided smirk
            for (const side of [-1, 1]) {
                const cx = x + side * ex;
                g += `<circle cx="${cx}" cy="${ey}" r="${17 * s}" fill="#ffffff" stroke="${ink}" stroke-width="${lw}"/>`;
                g += `<circle cx="${cx + 8 * s}" cy="${ey + 5 * s}" r="${7 * s}" fill="${ink}"/>`;
                g += `<path d="M ${cx - 19 * s} ${ey - 2 * s} L ${cx + 19 * s} ${ey - 2 * s} L ${cx + 19 * s} ${ey - 20 * s} L ${cx - 19 * s} ${ey - 20 * s} Z" fill="${body}"/>`;
                g += `<line x1="${cx - 18 * s}" y1="${ey - 2 * s}" x2="${cx + 18 * s}" y2="${ey - 2 * s}" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
            }
            g += `<path d="M ${x - 24 * s} ${cy + 16 * s} Q ${x + 8 * s} ${cy + 22 * s} ${x + 30 * s} ${cy + 6 * s}" fill="none" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
        } else if (face === "stern") {
            // brows pulled down toward the middle and a flat, slightly downturned mouth
            for (const side of [-1, 1]) {
                const cx = x + side * ex;
                g += `<circle cx="${cx}" cy="${ey + 2 * s}" r="${15 * s}" fill="#ffffff" stroke="${ink}" stroke-width="${lw}"/>`;
                g += `<circle cx="${cx}" cy="${ey + 4 * s}" r="${6.5 * s}" fill="${ink}"/>`;
                g += `<line x1="${cx + side * 22 * s}" y1="${ey - 26 * s}" x2="${cx - side * 16 * s}" y2="${ey - 16 * s}" stroke="${ink}" stroke-width="${lw * 1.2}" stroke-linecap="round"/>`;
            }
            g += `<path d="M ${x - 26 * s} ${cy + 20 * s} Q ${x} ${cy + 10 * s} ${x + 26 * s} ${cy + 20 * s}" fill="none" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
        } else if (face === "uneasy") {
            // one brow raised, eyes glancing sideways, a wavy mouth
            for (const side of [-1, 1]) {
                const cx = x + side * ex;
                g += `<circle cx="${cx}" cy="${ey}" r="${17 * s}" fill="#ffffff" stroke="${ink}" stroke-width="${lw}"/>`;
                g += `<circle cx="${cx - 8 * s}" cy="${ey}" r="${7 * s}" fill="${ink}"/>`;
                const lift = side === 1 ? 12 * s : 0;
                g += `<path d="M ${cx - 16 * s} ${ey - 26 * s - lift * 0.4} Q ${cx} ${ey - 34 * s - lift} ${cx + 16 * s} ${ey - 26 * s - lift * 0.4}" fill="none" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
            }
            g += `<path d="M ${x - 28 * s} ${cy + 16 * s} q ${9 * s} ${-8 * s} ${18 * s} 0 t ${18 * s} 0 t ${18 * s} 0" fill="none" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
        }
        // sparks
        if (sparkle > 0) {
            const c = KIT.assetColors.openness;
            for (const a of [25, 155, 0, 180]) {
                const r0 = 135 * s, r1 = r0 + 30 * s * sparkle, rad = (a * Math.PI) / 180;
                g += `<line x1="${x + Math.cos(rad) * r0}" y1="${cy - 25 * s - Math.sin(rad) * r0}" x2="${x + Math.cos(rad) * r1}" y2="${cy - 25 * s - Math.sin(rad) * r1}" stroke="${c}" stroke-width="${7 * s}" stroke-linecap="round" opacity="${sparkle}"/>`;
            }
        }
        if (label) {
            g += KIT.text({ x, y: y + 175 * s, text: label, size: Math.max(28, 34 * s), weight: 600, anchor: "middle" });
        }
        return `<g opacity="${opacity}">${g}</g>`;
    }

    /**
     * Draws one of the 19 values as a pill in its group's color.
     *
     * @param options.x, options.y - Where the pill goes (y is its top; anchor as for KIT.pill).
     * @param options.value - The value's short name, a key of the group table above (e.g. "novelty").
     * @param options.size - Text size (default 30).
     * @param options.anchor - "start", "middle", or "end" (default "start").
     * @param options.lit - 0 to 1: how highlighted the pill is (a stronger fill and border) (default 0).
     * @param options.opacity - Default 1.
     * @returns The pill's SVG.
     */
    function valuePill(options) {
        const { x, y, value, size = 30, anchor = "start", lit = 0, opacity = 1 } = options;
        const group = GROUP[value];
        if (!group) throw new Error(`valuePill: unknown value "${value}"`);
        const color = KIT.assetColors[group];
        const fill = KIT.mix(KIT.colors.background, color, 0.22 + 0.35 * lit);
        const border = KIT.mix(KIT.colors.background, color, 0.55 + 0.45 * lit);
        return KIT.pill({ x, y, text: value, size, anchor, fill, borderColor: border, textColor: KIT.colors.text, opacity });
    }

    /**
     * Draws a value tag: a small colored dot with the group's name, for legends and labels.
     *
     * @param options.x, options.y - The dot's center.
     * @param options.group - "openness", "transcendence", "conservation", or "enhancement".
     * @param options.text - The label (default: the group's full name).
     * @param options.size - Text size (default 30).
     * @param options.opacity - Default 1.
     */
    function groupTag(options) {
        const names = {
            openness: "Openness to change", transcendence: "Self-transcendence",
            conservation: "Conservation", enhancement: "Self-enhancement",
        };
        const { x, y, group, text = names[group], size = 30, opacity = 1 } = options;
        return `<circle cx="${x}" cy="${y}" r="${size * 0.35}" fill="${KIT.assetColors[group]}" opacity="${opacity}"/>`
            + KIT.text({ x: x + size * 0.7, y: y + size * 0.35, text, size, opacity });
    }

    KIT.addAssets({ robot, valuePill, groupTag });
})();
