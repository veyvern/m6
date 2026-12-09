// Native HLSL 6.6 replacement for 6318f669e4f17d65.pixel (PS_CompositeNMB_97148495_Wrapped).
// Original Mission 6 / veyvern/m6 port: exact 1:1 reconstruction of all post-process stages
// (depth linearization, scene+overlay, dual-ramp screen tint, vignette blur, eye adaptation,
//  vignette tint, analytic filmic or 3D-LUT grading + bilateral local tonemap + blue-noise bloom
//  + 1D shaper + depth-blended secondary/tertiary 3D LUTs + display LUT, 1D-curve vignette,
//  optional sRGB OETF, scotopic night vision, lens/dirt overlay, and blue-noise TPDF dither).

#include "view_heap_layout.hlsli"

static const uint SHIFT_MAX_SLOT = 2097151u;

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);
SamplerState s2 : register(s2, space0);

struct PSIn
{
    float4 pos : SV_Position;
    float4 tc0 : TEXCOORD0;
    float  tc1 : TEXCOORD1;
};

uint view_slot(uint tbl, uint byte_off)
{
    uint raw = t_tables.Load(((tbl + byte_off) >> 5u) << 2u);
    return min(raw, NULL_SLOT);
}

ByteAddressBuffer open_cbv(uint tbl, uint byte_off, out uint base)
{
    uint raw = t_tables.Load(((tbl + byte_off) >> 5u) << 2u);
    bool inline_heap = (raw >> 31u) != 0u;
    base = inline_heap ? (raw << 4u) : 0u;
    uint slot = min(inline_heap ? HEAP_VIEW_SLOT : raw, NULL_SLOT);
    return ResourceDescriptorHeap[slot];
}

ByteAddressBuffer open_raw_srv(uint tbl, uint byte_off, out uint base)
{
    uint raw = t_tables.Load(((tbl + byte_off) >> 5u) << 2u);
    bool inline_heap = (raw >> 31u) != 0u;
    uint slot = min(inline_heap ? HEAP_VIEW_SLOT : raw, NULL_SLOT);
    uint shift = t_shifts.Load(min(raw, SHIFT_MAX_SLOT) << 2u);
    base = inline_heap ? (raw << 4u) : shift;
    return ResourceDescriptorHeap[slot];
}

float eval_vignette1(float2 uv, float4 cb592, float4 cb624, float4 cb640, float strength)
{
    float2 d = uv - cb592.xy;
    float2 rot = float2(dot(cb624.xy, d), dot(cb624.zw, d)) * cb592.zw;
    float r2 = dot(rot, rot) - cb640.x;
    float t = max(0.0f, cb640.w * r2);
    if (t < 1.0f)
    {
        return strength * (1.0f - exp2(-10.0f * t));
    }
    float tail = (t > 1.0f) ? exp2(10.0f * (t - 2.0f)) : 0.0f;
    return strength * (0.998049974f + tail);
}

float eval_adapt_ev(
    float L,
    bool flagAdapt,
    ByteAddressBuffer cb,
    uint cbBase,
    uint tblB,
    float4 cb1008)
{
    if (!flagAdapt)
    {
        float4 cb896 = asfloat(cb.Load4(cbBase + 896u));
        float cb912x = asfloat(cb.Load(cbBase + 912u));
        return cb896.y * (0.693147182f * log2(cb896.w + L)) + (cb896.z + (cb912x * L - 10.0f));
    }

    float4 cb1024 = asfloat(cb.Load4(cbBase + 1024u));
    float baseEv = log2(cb1024.x / max(9.99999997e-07f, L));
    float bias;
    if (asuint(cb1024.w) != 0u)
    {
        bias = cb1024.z;
    }
    else
    {
        float u = (clamp(baseEv, cb1008.x, cb1008.y) - cb1008.x) / (cb1008.y - cb1008.x);
        Texture1D<float4> texEvCurve = ResourceDescriptorHeap[view_slot(tblB, 448u)];
        bias = clamp(texEvCurve.SampleLevel(s1, u, 0.0f).x, cb1008.z, cb1008.w);
    }
    return cb1024.y * bias + baseEv;
}

float shape_adapt_ev(float ev, float4 cb1056)
{
    float e = clamp(ev, cb1056.x, cb1056.y);
    e = cb1056.z + ((cb1056.w * abs(e)) * sign(e) + e);
    return clamp(e, cb1056.x, cb1056.y);
}

float apply_shaper_1d(float c, float4 cb1328, float4 cb1280, float4 cb1344, Texture1D<float4> texShaper)
{
    if (c < cb1328.x)
    {
        return cb1344.x * (c - cb1328.x) + cb1328.z;
    }
    if (c > cb1328.y)
    {
        return cb1344.y * (c - cb1328.y) + cb1328.w;
    }
    return texShaper.SampleLevel(s1, cb1280.y * c + cb1280.z, 0.0f).x;
}

float4 main(PSIn input) : SV_Target0
{
    uint tblA = ud[2].x;
    uint tblB = ud[2].y;
    float2 uv = input.tc0.xy;

    // Stage 1: Primary CBV, depth linearization, scene + overlay composite.
    uint cbBase;
    ByteAddressBuffer cb = open_cbv(tblB, 1344u, cbBase);

    float4 cb1296 = asfloat(cb.Load4(cbBase + 1296u));
    bool useLut = (asuint(cb1296.y) != 0u);
    bool useShaper1D = useLut && (cb.Load(cbBase + 1280u) != 0u);

    float4 cb784 = asfloat(cb.Load4(cbBase + 784u));

    Texture2D<float4> texDepth = ResourceDescriptorHeap[view_slot(tblB, 1024u)];
    float depth = texDepth.SampleLevel(s0, uv, 0.0f).x;

    float4 cb0 = asfloat(cb.Load4(cbBase + 0u));
    float linDepth = cb0.z / ((cb0.w + 1.0f) - depth);
    bool flagAdapt = (cb.Load(cbBase + 1040u) != 0u);

    Texture2D<float4> texScene = ResourceDescriptorHeap[view_slot(tblB, 1216u)];
    float3 scene = texScene.Sample(s1, uv).rgb;

    Texture2D<float4> texOverlay = ResourceDescriptorHeap[view_slot(tblB, 320u)];
    float4 ov = texOverlay.SampleLevel(s2, uv, 0.0f);
    float3 col = (1.0f - ov.a) * scene + ov.rgb;

    // Stage 2: Dual-ramp vertical (uv.y) and horizontal (uv.x) screen tint.
    float4 cb656 = asfloat(cb.Load4(cbBase + 656u));
    float4 cb672 = asfloat(cb.Load4(cbBase + 672u));
    float4 cb688 = asfloat(cb.Load4(cbBase + 688u));
    float4 cb704 = asfloat(cb.Load4(cbBase + 704u));
    float4 cb720 = asfloat(cb.Load4(cbBase + 720u));
    float4 cb736 = asfloat(cb.Load4(cbBase + 736u));
    float4 cb752 = asfloat(cb.Load4(cbBase + 752u));
    float4 cb768 = asfloat(cb.Load4(cbBase + 768u));
    float minClamp = asfloat(cb.Load(cbBase + 800u));

    Texture2D<float4> texMeta = ResourceDescriptorHeap[view_slot(tblB, 128u)];
    float3 m2 = texMeta.Load(int3(2, 0, 0)).rgb;
    float3 m3 = texMeta.Load(int3(3, 0, 0)).rgb;

    float vLowT  = saturate(cb656.w + saturate(cb704.y * uv.y));
    float vHighT = saturate(saturate(cb704.x * saturate(uv.y - cb672.w)) - cb688.w);
    float3 vCol0 = max(minClamp, cb704.z * m2.x + cb656.xyz);
    float3 vCol1 = max(minClamp, cb704.w * m2.y + cb672.xyz);
    float3 vCol2 = max(minClamp, cb720.x * m2.z + cb688.xyz);
    float3 vMid  = lerp(vCol1, 0.5f * (vCol2 + vCol0), cb784.z);
    float3 vTint = lerp(lerp(vCol0, vMid, vLowT), lerp(vMid, vCol2, vHighT), uv.y);

    float hLowT  = saturate(cb736.x + saturate(cb768.z * uv.x));
    float hHighT = saturate(saturate(cb768.y * saturate(uv.x - cb752.x)) - cb768.x);
    float3 hCol0 = max(minClamp, cb768.w * m3.x + cb720.yzw);
    float3 hCol1 = max(minClamp, cb784.x * m3.y + cb736.yzw);
    float3 hCol2 = max(minClamp, cb784.y * m3.z + cb752.yzw);
    float3 hMid  = lerp(hCol1, 0.5f * (hCol2 + hCol0), cb784.w);
    float3 hTint = lerp(lerp(hCol0, hMid, hLowT), lerp(hMid, hCol2, hHighT), uv.x);

    col = col * vTint * hTint;

    // Shared elliptical vignette-1 factor (used in Stage 3 blur and Stage 4 tint).
    float4 cb80  = asfloat(cb.Load4(cbBase + 80u));
    float4 cb608 = asfloat(cb.Load4(cbBase + 608u));
    float vig1 = 0.0f;
    if (asuint(cb608.w) != 0u)
    {
        float4 cb592 = asfloat(cb.Load4(cbBase + 592u));
        float4 cb624 = asfloat(cb.Load4(cbBase + 624u));
        float4 cb640 = asfloat(cb.Load4(cbBase + 640u));
        vig1 = eval_vignette1(uv, cb592, cb624, cb640, cb608.w);
    }

    // Stage 3: Vignette-masked blur blend.
    if (asuint(cb80.x) != 0u)
    {
        float blurW = saturate(saturate(vig1) * cb80.y + cb80.x);
        Texture2D<float4> texBlur = ResourceDescriptorHeap[view_slot(tblB, 1152u)];
        float3 blur = texBlur.Sample(s1, uv).rgb;
        col = lerp(col, blur, blurW);
    }

    // Stage 4: Pre-exposure scale, eye adaptation, and vignette tint.
    uint preExpBase;
    ByteAddressBuffer preExpBuf = open_raw_srv(tblA, 128u, preExpBase);
    float preExp = asfloat(preExpBuf.Load(preExpBase));
    col *= preExp;

    static const float3 LUMA_W = float3(0.212500006f, 0.715399981f, 0.0720999986f);
    float luma = dot(col, LUMA_W);
    float scotFactor = 0.0399999991f / (0.0399999991f + luma);

    float2 adaptW;
    if (flagAdapt)
    {
        Buffer<float4> buf0 = ResourceDescriptorHeap[view_slot(tblB, 0u)];
        adaptW = saturate(buf0.Load(0).xy);
    }
    else
    {
        adaptW = saturate(asfloat(cb.Load4(cbBase + 992u)).zw);
    }

    float exposure = input.tc0.z;
    if (adaptW.x != 0.0f || adaptW.y != 0.0f)
    {
        Texture2D<float4> texAdapt = ResourceDescriptorHeap[view_slot(tblB, 256u)];
        float3 adaptCol = texAdapt.Sample(s1, uv).rgb * preExp;
        float4 cb1072 = asfloat(cb.Load4(cbBase + 1072u));
        float adaptLuma = clamp(dot(adaptCol, LUMA_W), cb1072.y, cb1072.z);

        float4 cb1008 = asfloat(cb.Load4(cbBase + 1008u));
        float4 cb1056 = asfloat(cb.Load4(cbBase + 1056u));

        float ev1 = lerp(input.tc1, shape_adapt_ev(eval_adapt_ev(adaptLuma, flagAdapt, cb, cbBase, tblB, cb1008), cb1056), adaptW.x);
        float ev2 = lerp(ev1,       shape_adapt_ev(eval_adapt_ev(luma,      flagAdapt, cb, cbBase, tblB, cb1008), cb1056), adaptW.y);
        exposure = exp2(ev2);
    }

    if (asuint(cb608.w) != 0u)
    {
        col = lerp(col, cb608.rgb * col, vig1);
    }

    // Shared frame index & blue-noise texture (used in LUT bloom jitter and final dither).
    uint frameBase;
    ByteAddressBuffer frameBuf = open_raw_srv(tblA, 192u, frameBase);
    uint frameIdx = frameBuf.Load(frameBase + 1520u);
    Texture2DArray<float4> texBN = ResourceDescriptorHeap[view_slot(tblA, 672u)];

    // Stage 5: Analytic filmic tonemap (!useLut) vs full 3D-LUT grading pipeline (useLut).
    if (!useLut)
    {
        Buffer<float4> bufTone = ResourceDescriptorHeap[view_slot(tblB, 32u)];
        float4 t0 = bufTone.Load(0);
        float4 t1 = bufTone.Load(1);
        float3 x = max(0.0f, col * exposure);
        float3 num = (x * t0.x + t1.x) * x + t1.y;
        float3 den = (x * t0.x + t0.y) * x + t1.z;
        col = saturate((num / den - t1.w) * t0.z);
    }
    else
    {
        // 5a. Bilateral local tonemapping gain.
        float4 cb960 = asfloat(cb.Load4(cbBase + 960u));
        float localGain = 1.0f;
        if (asuint(cb960.x) != 0u)
        {
            float4 m4 = texMeta.Load(int3(4, 0, 0));
            float cb976x = asfloat(cb.Load(cbBase + 976u));
            float logExp = log2(input.tc0.z);
            float logLuma = log2(luma + 9.99999994e-09f);
            float logMin  = log2(m4.y + 9.99999994e-09f);
            float logMax  = log2(m4.z + 9.99999994e-09f);
            float zCoord  = (0.96875f * (logLuma - logMin)) / max(9.99999994e-09f, logMax - logMin) + 0.015625f;

            Texture3D<float4> texBilateral = ResourceDescriptorHeap[view_slot(tblB, 1184u)];
            float2 grid = texBilateral.Sample(s1, float3(uv, zCoord)).rg;
            Texture2D<float4> texBaseLog = ResourceDescriptorHeap[view_slot(tblB, 928u)];
            float baseLog = texBaseLog.Sample(s1, uv).r;

            float filtLog = (grid.y < 0.00100000005f) ? baseLog : (grid.x / grid.y);
            float curLog  = logExp + logLuma;
            float refLog  = cb976x * (baseLog - filtLog) + (filtLog + logExp);
            float shifted = refLog + 2.47393107f;
            float slope   = (shifted > 0.0f) ? cb960.z : cb960.y;
            localGain = exp2(slope * shifted + (cb960.w * (curLog - refLog) + (-2.47393107f - curLog)));
        }

        // 5b. Blue-noise jittered bloom add, exposure, and optional pivot power curve.
        float4 cb64   = asfloat(cb.Load4(cbBase + 64u));
        float4 cb1312 = asfloat(cb.Load4(cbBase + 1312u));

        uint cb1312Base;
        ByteAddressBuffer cb1312Buf = open_cbv(tblB, 1312u, cb1312Base);
        float2 invRes = asfloat(cb1312Buf.Load4(cb1312Base + 64u)).xy;

        int2 ipos = int2(input.pos.xy);
        int bnSlice = int(frameIdx & 31u);
        float bn0 = texBN.Load(int4(ipos.x & 63, ipos.y & 63, bnSlice, 0)).r;
        float bn1 = texBN.Load(int4(ipos.y & 63, ipos.x & 63, bnSlice, 0)).r;
        float2 bloomUV = (invRes * cb64.y) * (float2(bn0, bn1) * 2.0f - 1.0f) + uv;

        Texture2D<float4> texBloom = ResourceDescriptorHeap[view_slot(tblB, 1248u)];
        float3 bloom = texBloom.Sample(s2, bloomUV).rgb * preExp;

        col = cb64.x * bloom + (localGain * col);
        col = max(0.0f, col * input.tc0.z);

        if (asuint(cb1312.y) != 0u)
        {
            float pivot = cb1312.x;
            col = pivot * exp2(cb1296.w * log2(col / pivot));
        }

        // 5c. Optional 1D shaper LUT.
        if (useShaper1D)
        {
            float4 cb1328 = asfloat(cb.Load4(cbBase + 1328u));
            float4 cb1280 = asfloat(cb.Load4(cbBase + 1280u));
            float4 cb1344 = asfloat(cb.Load4(cbBase + 1344u));
            Texture1D<float4> texShaper = ResourceDescriptorHeap[view_slot(tblB, 704u)];
            col.r = apply_shaper_1d(col.r, cb1328, cb1280, cb1344, texShaper);
            col.g = apply_shaper_1d(col.g, cb1328, cb1280, cb1344, texShaper);
            col.b = apply_shaper_1d(col.b, cb1328, cb1280, cb1344, texShaper);
        }

        // 5d. Primary log-encoded 3D grading LUT.
        float3 logCoord = 0.0692640767f * log2(col + 0.00310505205f) + 0.592205286f;
        Texture3D<float4> texLut1 = ResourceDescriptorHeap[view_slot(tblB, 576u)];
        float3 graded = texLut1.SampleLevel(s1, logCoord, 0.0f).rgb;

        // 5e. Optional depth-blended secondary & tertiary 3D LUTs.
        uint lutCfgBase;
        ByteAddressBuffer lutCfg = open_raw_srv(tblB, 96u, lutCfgBase);
        if (asint(lutCfg.Load(lutCfgBase)) >= 1)
        {
            Texture3D<float4> texLut2 = ResourceDescriptorHeap[view_slot(tblB, 768u)];
            float3 lut2 = texLut2.SampleLevel(s1, 0.969696999f * graded + 0.0151515156f, 0.0f).rgb;

            float4 lp0 = asfloat(lutCfg.Load4(lutCfgBase + 16u)); // +16, +20, +24, +28
            float4 lp1 = asfloat(lutCfg.Load4(lutCfgBase + 32u)); // +32, +36, +40, +44
            float2 lp2 = asfloat(lutCfg.Load2(lutCfgBase + 48u)); // +48, +52

            Texture2D<float4> texMask = ResourceDescriptorHeap[view_slot(tblB, 1120u)];
            float3 maskTex = texMask.Sample(s1, uv).rgb;

            float w1 = saturate(((linDepth < lp0.z) ? saturate((linDepth - lp0.x) * lp0.y) : saturate(1.0f - lp0.w * (linDepth - lp0.z))) + lp1.x);
            graded = lerp(graded, lut2, w1);

            Texture3D<float4> texLut3 = ResourceDescriptorHeap[view_slot(tblB, 192u)];
            float3 lut3 = texLut3.SampleLevel(s1, 0.969696999f * graded + 0.0151515156f, 0.0f).rgb;

            float w2 = saturate(((linDepth < lp1.w) ? saturate((linDepth - lp1.y) * lp1.z) : saturate(1.0f - lp2.x * (linDepth - lp1.w))) + lp2.y);
            float maskLuma = dot(maskTex, float3(0.212599993f, 0.715200007f, 0.0722000003f));
            graded = lerp(graded, lut3, w2 * maskLuma);
        }

        // 5f. Final display-transform 3D LUT.
        float3 lin  = 0.180000007f * exp2(14.0f * (graded - 0.41837731f)) + 1.00000001e-07f;
        float3 logD = 0.0714285746f * log2(lin) + 0.595086694f;
        float invSize = 1.0f / cb1312.z;
        float3 dispCoord = ((cb1312.z - 1.0f) * invSize) * logD + (0.5f * invSize);
        Texture3D<float4> texDispLut = ResourceDescriptorHeap[view_slot(tblB, 992u)];
        col = texDispLut.SampleLevel(s1, dispCoord, 0.0f).rgb;
    }

    // Stage 6a: 1D-curve vignette with optional tone-compressed rolloff.
    float4 cb544 = asfloat(cb.Load4(cbBase + 544u));
    if (asuint(cb544.w) != 0u)
    {
        float4 cb528 = asfloat(cb.Load4(cbBase + 528u));
        float4 cb560 = asfloat(cb.Load4(cbBase + 560u));
        float4 cb576 = asfloat(cb.Load4(cbBase + 576u));

        float2 d = uv - cb528.xy;
        float2 rot = float2(dot(cb560.xy, d), dot(cb560.zw, d)) * cb528.zw;
        float r = saturate((dot(rot, rot) - cb576.x) * cb576.w);

        Texture1D<float4> texVig1D = ResourceDescriptorHeap[view_slot(tblB, 160u)];
        float vW = cb544.w * texVig1D.Sample(s1, r).a;

        if (cb576.z > 1.0f)
        {
            float3 comp = col / (col + cb576.z);
            float3 target = clamp(cb544.rgb, 0.0f, 0.5f);
            float3 blended = lerp(comp, target, vW);
            col = (cb576.z * blended) / max(9.99999997e-07f, 1.0f - blended);
        }
        else
        {
            col = lerp(col, cb544.rgb, vW);
        }
    }

    // Stage 6b: Optional piecewise sRGB OETF (!useLut).
    uint cb1280Base;
    ByteAddressBuffer cb1280Buf = open_cbv(tblB, 1280u, cb1280Base);
    if (!useLut)
    {
        float linSlope = asfloat(cb1280Buf.Load4(cb1280Base + 32u)).w;
        float4 oetf = asfloat(cb1280Buf.Load4(cb1280Base + 48u));
        float3 powPart = exp2(oetf.x * log2(col)) * oetf.y - oetf.z;
        float3 linPart = linSlope * col;
        col = select(col < 0.00313080009f, linPart, powPart);
    }

    // Stage 6c: Scotopic / night-vision desaturation.
    float4 cb1104 = asfloat(cb.Load4(cbBase + 1104u));
    float4 cb1120 = asfloat(cb.Load4(cbBase + 1120u));
    float4 cb1152 = asfloat(cb.Load4(cbBase + 1152u));

    float X = max(0.00999999978f, dot(col, float3(0.514900029f, 0.324400008f, 0.160699993f)));
    float Y = max(0.0f,           dot(col, float3(0.265399992f, 0.670400023f, 0.064199999f)));
    float Z = max(0.0f,           dot(col, float3(0.0248000007f, 0.124799997f, 0.850399971f)));
    float scotY = ((1.33000004f * (1.0f + (Z + Y) / X) - 1.67999995f) * Y) * cb1104.w;
    float scotW = saturate(scotFactor * cb1120.x + cb1120.y);
    col = lerp(col, scotY * cb1104.xyz, scotW);

    // Stage 6d: Optional lens/dirt overlay.
    if (asuint(cb1152.w) != 0u)
    {
        float4 cb1168 = asfloat(cb.Load4(cbBase + 1168u));
        float sx = lerp(cb1168.x, cb1168.y, uv.x);
        float sy = lerp(cb1168.w, cb1168.z, uv.y);
        float u2 = (cb1152.z * (uv.x - 0.5f)) / sy + (0.5f - cb1152.x);
        float v2 = (cb1152.z * (uv.y - 0.5f)) / sx + (0.5f - cb1152.y);
        Texture2D<float4> texDirt = ResourceDescriptorHeap[view_slot(tblB, 1056u)];
        float3 dirt = texDirt.Sample(s1, float2(u2, v2)).rgb;
        col = lerp(col, dirt, cb1152.w);
    }

    // Stage 6e: Final blue-noise dither & output.
    uint ditherMode = cb1280Buf.Load4(cb1280Base + 0u).w;
    float3 ditherAmp = asfloat(cb.Load4(cbBase + 384u)).xyz;

    uint2 upos = uint2(input.pos.xy);
    float bn = texBN.Load(int4(upos.x & 63u, upos.y & 63u, frameIdx & 31u, 0)).r;
    float lumaOut = dot(col, LUMA_W);

    float d = bn * 2.0f - 1.0f;
    if (ditherMode != 0u)
    {
        d = (1.0f - sqrt(1.0f - abs(d))) * sign(d);
    }

    float3 outRGB = ditherAmp * d + col;
    if (ditherMode == 0u)
    {
        return saturate(float4(outRGB, lumaOut));
    }
    return float4(outRGB, lumaOut);
}
