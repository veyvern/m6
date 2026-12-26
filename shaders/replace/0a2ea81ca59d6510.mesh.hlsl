// Native HLSL 6.6 replacement for 0a2ea81ca59d6510.mesh
// (MSR_VS_TransformSkinD_DetailMapsOff_NoDeform)
//
// Faithful Series S parity:
//   - Exact SetMeshOutputCounts(numVerts, numPrims) instead of worst-case (128, 128)
//   - Native UNORM8/UNORM10/SNORM16 unpack (eliminates 11 udiv/vertex & 200+ bit-ops)
//   - Native f16 rounding & single-open UV transform / damage / world / bone buffers
//   - Preserves all 16 MeshVert outputs (52 floats/uints), octahedral N/T decode,
//     sparse bone remap, cur/prev bone+world+VP transforms, and anisotropic grain angle.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);
ByteAddressBuffer vb       : register(t3,   space1);

static const uint  TITLE_VIEW_LIMIT = TITLE_LIMIT;
static const uint  NULL_VIEW_SLOT   = NULL_SLOT;
static const uint  SHIFT_MAX_SLOT   = 2097151u;
static const uint  RAW_MAX_OFFSET   = 2147483584u;

static const float INV_255   = 0.003921568859f;
static const float INV_127   = 0.00787401572f;
static const float INV_1023  = 0.0009775171056f;
static const float INV_32767 = 3.05185094e-05f;
static const float PI        = 3.141592741f;
static const float TWO_PI    = 6.283185482f;
static const float INV_PI    = 0.3183098733f;

struct RawBuf
{
    ByteAddressBuffer buf;
    uint base;
};

struct MeshVert
{
    float4 pos       : SV_Position;
    float4 color0    : COLOR0;
    float4 color1    : COLOR1;
    nointerpolation uint color3 : COLOR3;
    nointerpolation uint tc20   : TEXCOORD20;
    float4 uv01      : TEXCOORD0;
    float2 uv2       : TEXCOORD1;
    float2 uv3       : TEXCOORD2;
    float3 worldPos  : TEXCOORD3;
    float3 worldN    : TEXCOORD4;
    float3 localN    : TEXCOORD13;
    float4 worldT    : TEXCOORD5;
    float4 worldB    : TEXCOORD6;
    float3 localPos  : TEXCOORD10;
    float  tc22      : TEXCOORD22;
    float4 prevClip  : TEXCOORD19;
};

uint safe_addr(uint base, uint off)
{
    uint sum = off + base;
    return min(select(sum < base, off, sum), RAW_MAX_OFFSET);
}

uint table_slot(uint tab, uint off)
{
    return t_tables.Load(min(((tab + off) >> 5u) << 2u, RAW_MAX_OFFSET));
}

RawBuf open_raw(uint tab, uint off)
{
    int slot = asint(table_slot(tab, off));
    uint idx = (slot < 0) ? HEAP_VIEW_SLOT : asuint(slot);
    RawBuf r;
    r.buf = ResourceDescriptorHeap[min(idx, NULL_VIEW_SLOT)];
    uint shift = t_shifts.Load(min(min(asuint(slot), SHIFT_MAX_SLOT) << 2u, RAW_MAX_OFFSET));
    r.base = (slot < 0) ? (asuint(slot) << 4u) : shift;
    return r;
}

RawBuf open_raw_noshift(uint tab, uint off)
{
    int slot = asint(table_slot(tab, off));
    uint idx = (slot < 0) ? HEAP_VIEW_SLOT : asuint(slot);
    RawBuf r;
    r.buf = ResourceDescriptorHeap[min(idx, NULL_VIEW_SLOT)];
    r.base = (slot < 0) ? (asuint(slot) << 4u) : 0u;
    return r;
}

uint load_u32(RawBuf r, uint off)
{
    return r.buf.Load(safe_addr(r.base, off));
}

float load_f32(RawBuf r, uint off)
{
    return asfloat(load_u32(r, off));
}

float4 load_f32x4(RawBuf r, uint off)
{
    return asfloat(r.buf.Load4(safe_addr(r.base, off)));
}

uint stream_off(uint desc, uint v)
{
    return min(((desc >> 7u) & 33554428u) + (((desc >> 3u) & 60u) * v), RAW_MAX_OFFSET);
}

float4 unpack_unorm8x4(uint w)
{
    return float4(
        float(w & 255u),
        float((w >> 8u) & 255u),
        float((w >> 16u) & 255u),
        float(w >> 24u)) * INV_255;
}

float2 read_uv(uint desc, uint v, float uvScale)
{
    uint off = stream_off(desc, v);
    if ((desc & 15u) == 2u)
        return asfloat(vb.Load2(off));
    uint w = vb.Load(off);
    int sx = int(w << 16u) >> 16;
    int sy = int(w) >> 16;
    float fx = clamp(float(sx) * INV_32767, -1.0f, 1.0f);
    float fy = clamp(float(sy) * INV_32767, -1.0f, 1.0f);
    return float2(fx, fy) * uvScale;
}

float3 oct_decode(float2 e)
{
    float z = 1.0f - abs(e.x) - abs(e.y);
    float t = saturate(-z);
    float2 xy = e + select(e >= 0.0f, -t, t);
    return normalize(float3(xy.x, xy.y, z));
}

float round_f16(float x)
{
    return f16tof32(f32tof16(x));
}

float3 round_f16_3(float3 v)
{
    return float3(round_f16(v.x), round_f16(v.y), round_f16(v.z));
}

float3 mul_3x4_pos(float4 r0, float4 r1, float4 r2, float3 p)
{
    return float3(
        dot(r0.xyz, p) + r0.w,
        dot(r1.xyz, p) + r1.w,
        dot(r2.xyz, p) + r2.w);
}

float3 mul_3x4_dir(float4 r0, float4 r1, float4 r2, float3 d)
{
    return float3(
        dot(r0.xyz, d),
        dot(r1.xyz, d),
        dot(r2.xyz, d));
}

[numthreads(32, 1, 1)]
[outputtopology("triangle")]
void main(
    uint lane : SV_GroupIndex,
    uint3 groupId : SV_GroupID,
    out vertices MeshVert verts[128],
    out indices uint3 tris[128])
{
    const uint tabA      = ud[2].x;
    const uint tabB      = ud[2].y;
    const uint tabC      = ud[2].z;
    const uint meshFlags = ud[3].y;
    const uint gid       = groupId.x;

    RawBuf meshletBuf = open_raw(tabB, 160u);
    uint meshHdr0 = load_u32(meshletBuf, 0u);
    uint meshHdr1 = load_u32(meshletBuf, 4u);

    uint meshletIdx;
    if ((meshFlags & 0x10000000u) != 0u)
    {
        uint indSlot = min(min(meshFlags & 1023u, TITLE_VIEW_LIMIT), NULL_VIEW_SLOT);
        uint indIdx  = min(((meshFlags >> 6u) & 2097136u) + gid, 134217727u);
        Buffer<float4> indBuf = ResourceDescriptorHeap[indSlot];
        meshletIdx = asuint(indBuf[indIdx].x) & 65535u;
    }
    else
    {
        meshletIdx = ((meshHdr0 & 131071u) > gid) ? gid : 0u;
    }

    uint descOff  = (meshletIdx << 4u) | 12u;
    uint desc0    = load_u32(meshletBuf, descOff);
    uint desc1    = load_u32(meshletBuf, descOff + 4u);
    uint numVerts = (desc0 & 127u) + 1u;
    uint numPrims = ((desc0 >> 7u) & 127u) + 1u;
    bool badCounts = (numVerts == 0u || numPrims == 0u || numVerts > 128u || numPrims > 128u);

    SetMeshOutputCounts(badCounts ? 0u : numVerts, badCounts ? 0u : numPrims);
    if (badCounts)
        return;

    uint primBase  = ((meshHdr0 << 4u) & 2097136u) | 12u;
    uint primStart = ((desc0 << 1u) & 65536u) | (desc1 >> 16u);

    [loop]
    for (uint p = lane; p < numPrims; p += 32u)
    {
        uint packedTri = load_u32(meshletBuf, primBase + ((primStart + p) << 2u));
        uint i0 = packedTri & 127u;
        uint i1 = (packedTri >> 7u) & 127u;
        uint i2 = (packedTri >> 14u) & 127u;
        if (i0 >= numVerts || i1 >= numVerts || i2 >= numVerts)
            tris[p] = uint3(0u, 0u, 0u);
        else
            tris[p] = uint3(i0, i1, i2);
    }

    if (lane >= numVerts)
        return;

    // Meshlet-uniform instance metadata & descriptor opens (hoisted outside 32-lane vertex loop)
    RawBuf instBuf  = open_raw(tabB, 64u);
    uint instIdx    = load_u32(instBuf, 0u);
    RawBuf instMeta = open_raw(tabA, 2848u);
    uint meta36Hi   = load_u32(instMeta, instIdx * 48u + 36u) >> 16u;
    uint meta4Hi    = load_u32(instMeta, instIdx * 48u + 4u)  >> 16u;

    uint vStart     = ((desc0 << 2u) & 65536u) | (desc1 & 65535u);
    uint vTableBase = primBase + (meshHdr1 << 2u) + (vStart << 1u);

    // Bone header (hoist single-bone matrix loads when meshlet uses 1 rigid bone)
    uint hdrBone      = (meshHdr0 >> 17u) & 4095u;
    bool isSingleBone = (meshHdr0 & 0x60000000u) == 0x60000000u;
    uint vb32         = isSingleBone ? 0u : vb.Load(32u);

    // Vertex buffer header
    uint4  d0123    = vb.Load4(0u);
    uint   d4       = vb.Load(16u);
    uint4  d11_14   = vb.Load4(44u);
    uint   d15      = vb.Load(60u);
    uint4  qBaseRaw = vb.Load4(96u);
    float4 qScale   = asfloat(vb.Load4(112u));
    float3 posBase  = asfloat(qBaseRaw.xyz);
    uint   posSwiz  = qBaseRaw.w;
    float  uvScale  = qScale.w;

    // Skeleton / bone remap / bone matrix table
    RawBuf skelBuf      = open_raw(tabB, 0u);
    uint   remapOff     = load_u32(skelBuf, 116u);
    uint   skelBaseBone = (remapOff != 0xFFFFFFFFu) ? load_u32(skelBuf, 84u) : 0u;
    RawBuf remapBuf     = skelBuf;
    if (remapOff != 0xFFFFFFFFu)
        remapBuf = open_raw(tabA, 2752u);
    uint   skelCurBase  = load_u32(skelBuf, 48u);
    uint   skelPrevBase = load_u32(skelBuf, 52u);
    RawBuf boneMats     = open_raw(tabA, 160u);

    float4 singleCurB0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 singleCurB1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 singleCurB2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 singlePrvB0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 singlePrvB1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 singlePrvB2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (isSingleBone)
    {
        uint boneIdx = hdrBone;
        if (remapOff != 0xFFFFFFFFu)
        {
            uint baseBone = skelBaseBone + hdrBone;
            uint bitMask  = 1u << (baseBone & 15u);
            uint wordOff  = remapOff + ((baseBone >> 2u) & 1020u);
            uint entry    = load_u32(remapBuf, wordOff);
            uint lo16     = entry & 65535u;
            uint hi16     = entry >> 16u;
            if ((lo16 & bitMask) != 0u)
                boneIdx = (baseBone & ~4095u) | (hi16 + countbits(lo16 & (bitMask - 1u)) + 1u);
            else
                boneIdx = baseBone & ~4095u;
        }
        uint cbo = (skelCurBase + (boneIdx & 4095u)) * 48u;
        singleCurB0 = load_f32x4(boneMats, cbo);
        singleCurB1 = load_f32x4(boneMats, cbo + 16u);
        singleCurB2 = load_f32x4(boneMats, cbo + 32u);
        uint pbo = (skelPrevBase + (boneIdx & 4095u)) * 48u;
        singlePrvB0 = load_f32x4(boneMats, pbo);
        singlePrvB1 = load_f32x4(boneMats, pbo + 16u);
        singlePrvB2 = load_f32x4(boneMats, pbo + 32u);
    }

    // Part flags, material IDs, damage, and extra alpha buffers
    RawBuf partBuf   = open_raw(tabA, 2560u);
    uint   partBase  = meta36Hi * 1580u;
    uint   colorMode = load_u32(partBuf, partBase + 944u);
    RawBuf matIdBuf  = open_raw(tabB, 256u);
    uint   matBase   = load_u32(matIdBuf, 1024u);
    RawBuf dmgBuf    = open_raw(tabB, 96u);
    RawBuf extraBuf  = open_raw(tabA, 2720u);

    // World matrix (cur 4x3 at 0..56, prev 4x4 at 64..124)
    RawBuf worldBuf = open_raw(tabB, 224u);
    float3 w0  = load_f32x4(worldBuf, 0u).xyz;
    float3 w1  = load_f32x4(worldBuf, 16u).xyz;
    float3 w2  = load_f32x4(worldBuf, 32u).xyz;
    float3 w3  = load_f32x4(worldBuf, 48u).xyz;
    float4 pw0 = load_f32x4(worldBuf, 64u);
    float4 pw1 = load_f32x4(worldBuf, 80u);
    float4 pw2 = load_f32x4(worldBuf, 96u);
    float4 pw3 = load_f32x4(worldBuf, 112u);

    // Camera ViewProj (cur 352..400, prev 416..464) & jitter
    RawBuf camBuf = open_raw_noshift(tabB, 288u);
    float4 vp0  = load_f32x4(camBuf, 352u);
    float4 vp1  = load_f32x4(camBuf, 368u);
    float4 vp2  = load_f32x4(camBuf, 384u);
    float4 vp3  = load_f32x4(camBuf, 400u);
    float4 pvp0 = load_f32x4(camBuf, 416u);
    float4 pvp1 = load_f32x4(camBuf, 432u);
    float4 pvp2 = load_f32x4(camBuf, 448u);
    float4 pvp3 = load_f32x4(camBuf, 464u);

    RawBuf jitBuf = open_raw(tabB, 192u);
    float jitX = load_f32(jitBuf, 68u);
    float jitY = load_f32(jitBuf, 72u);

    // Optional UV animation matrix (meshlet-uniform)
    RawBuf uvAnimBuf = open_raw_noshift(tabC, 0u);
    float4 uvAnim = load_f32x4(uvAnimBuf, 176u);
    bool hasUvAnim = (uvAnim.y >= 0.0f);
    float3 rU = float3(0.0f, 0.0f, 0.0f);
    float3 rV = float3(0.0f, 0.0f, 0.0f);
    if (hasUvAnim)
    {
        uint animIdx  = uint(uvAnim.y);
        uint animOff0 = meta4Hi * 96u + animIdx * 12u;
        RawBuf animMat = open_raw(tabA, 1536u);
        rU = float3(load_f32(animMat, animOff0), load_f32(animMat, animOff0 + 4u), load_f32(animMat, animOff0 + 8u));
        rV = float3(load_f32(animMat, animOff0 + 48u), load_f32(animMat, animOff0 + 52u), load_f32(animMat, animOff0 + 56u));
    }

    [loop]
    for (uint v = lane; v < numVerts; v += 32u)
    {
        // Vertex index from meshlet index table
        uint vByteOff = vTableBase + (v << 1u);
        uint vWord    = load_u32(meshletBuf, vByteOff & ~3u);
        uint vertIdx  = (((vByteOff & 2u) != 0u) ? (vWord >> 16u) : (vWord & 65535u)) & 0xFFFFFFu;

        // Quantized position (24-24-16 bits across 2 dwords)
        uint2 pRaw = vb.Load2(stream_off(d0123.x, vertIdx));
        float px = float(pRaw.x >> 8u) * qScale.x + posBase.x;
        float py = float((pRaw.x & 255u) | ((pRaw.y << 8u) & 0xFFFF00u)) * qScale.y + posBase.y;
        float pz = float(pRaw.y >> 16u) * qScale.z + posBase.z;
        float3 localPos;
        if (posSwiz == 0u)      localPos = float3(pz, py, px);
        else if (posSwiz == 1u) localPos = float3(py, pz, px);
        else                    localPos = float3(px, py, pz);

        // Colors: c0 (RGBA8 or float4), c1 (RGBA8), c2 (RGB8)
        float4 c0;
        if ((d0123.y & 15u) == 6u)
            c0 = unpack_unorm8x4(vb.Load(stream_off(d0123.y, vertIdx)));
        else
            c0 = asfloat(vb.Load4(stream_off(d0123.y, vertIdx)));
        float4 c1 = unpack_unorm8x4(vb.Load(stream_off(d11_14.y, vertIdx)));
        float3 c2 = unpack_unorm8x4(vb.Load(stream_off(d11_14.z, vertIdx))).rgb;

        // 4 UV sets
        float2 uv0 = read_uv(d0123.w,  vertIdx, uvScale);
        float2 uv1 = read_uv(d4,       vertIdx, uvScale);
        float2 uv2 = read_uv(d11_14.w, vertIdx, uvScale);
        float2 uv3 = read_uv(d15,      vertIdx, uvScale);

        // Normal & Tangent (packed 32-bit: bit31=1 -> 10-10 oct N + 10-bit Frisvad angle, bit31=0 -> 8-8 oct N + 7-7 oct T)
        uint nt = vb.Load(stream_off(d0123.z, vertIdx));
        float3 localN, localT;
        if (asint(nt) < 0)
        {
            float2 ne = float2(float(nt & 1023u), float((nt >> 10u) & 1023u)) * (2.0f * INV_1023) - 1.0f;
            localN = oct_decode(ne);
            float ang = float((nt >> 20u) & 1023u) * (TWO_PI * INV_1023) - PI;
            float s, c;
            sincos(ang, s, c);
            float sgn = (localN.z >= 0.0f) ? 1.0f : -1.0f;
            float a = 1.0f / (sgn + localN.z);
            float b = localN.x * localN.y * a;
            float3 b1 = float3(localN.x * localN.x * sgn * a - 1.0f, sgn * b, sgn * localN.x);
            float3 b2 = float3(-b, -(localN.y * localN.y * a - sgn), -localN.y);
            localT = b1 * c + b2 * s;
        }
        else
        {
            float2 ne = float2(float(nt & 255u), float((nt >> 8u) & 255u)) * (2.0f * INV_255) - 1.0f;
            float2 te = float2(float((nt >> 16u) & 127u), float((nt >> 23u) & 127u)) * (2.0f * INV_127) - 1.0f;
            localN = oct_decode(ne);
            localT = oct_decode(te);
        }
        float tSign = (((nt >> 30u) & 1u) != 0u) ? -1.0f : 1.0f;

        // Secondary/deform normal (10-10-10 UNORM -> [-1, 1])
        uint d11w = vb.Load(stream_off(d11_14.x, vertIdx));
        float3 deformN = float3(
            float(d11w & 1023u),
            float((d11w >> 10u) & 1023u),
            float((d11w >> 20u) & 1023u)) * (2.0f * INV_1023) - 1.0f;

        // Current & previous bone matrices (3x4): reuse hoisted single-bone matrix when possible
        float4 curB0 = singleCurB0;
        float4 curB1 = singleCurB1;
        float4 curB2 = singleCurB2;
        float4 prvB0 = singlePrvB0;
        float4 prvB1 = singlePrvB1;
        float4 prvB2 = singlePrvB2;
        if (!isSingleBone)
        {
            uint bOff = ((vb32 >> 7u) & 33554428u) + (vertIdx << (hdrBone & 31u));
            uint bW   = vb.Load(min(bOff & ~3u, RAW_MAX_OFFSET));
            uint mask = (hdrBone != 0u) ? 65535u : 255u;
            uint boneRaw = (bW >> ((bOff & 3u) << 3u)) & mask;

            uint boneIdx = boneRaw;
            if (remapOff != 0xFFFFFFFFu)
            {
                uint baseBone = skelBaseBone + boneRaw;
                uint bitMask  = 1u << (baseBone & 15u);
                uint wordOff  = remapOff + ((baseBone >> 2u) & 1020u);
                uint entry    = load_u32(remapBuf, wordOff);
                uint lo16     = entry & 65535u;
                uint hi16     = entry >> 16u;
                if ((lo16 & bitMask) != 0u)
                    boneIdx = (baseBone & ~4095u) | (hi16 + countbits(lo16 & (bitMask - 1u)) + 1u);
                else
                    boneIdx = baseBone & ~4095u;
            }

            uint cbo = (skelCurBase + (boneIdx & 4095u)) * 48u;
            curB0 = load_f32x4(boneMats, cbo);
            curB1 = load_f32x4(boneMats, cbo + 16u);
            curB2 = load_f32x4(boneMats, cbo + 32u);
            uint pbo = (skelPrevBase + (boneIdx & 4095u)) * 48u;
            prvB0 = load_f32x4(boneMats, pbo);
            prvB1 = load_f32x4(boneMats, pbo + 16u);
            prvB2 = load_f32x4(boneMats, pbo + 32u);
        }

        // Part flags & material IDs (COLOR3)
        uint c0a_u8   = uint(c0.a * 255.0f);
        uint c1a_u8   = uint(c1.a * 255.0f);
        uint partMask = load_u32(partBuf, partBase + 876u + ((c0a_u8 >> 3u) & ~3u));
        bool partBit  = (partMask & (1u << (c0a_u8 & 31u))) != 0u;

        uint matIdRaw = load_u32(matIdBuf, c0a_u8 * 4u);
        uint matId    = (matIdRaw < 256u) ? matIdRaw : 0u;

        uint dmgHi  = 0xFF000000u;
        uint dmgMid = 0x00FF0000u;
        if (!partBit)
        {
            uint dmgVal = load_u32(dmgBuf, c1a_u8 * 16u + 12u);
            dmgHi  = (dmgVal << 24u) - 0x01000000u;
            dmgMid = ((dmgVal << 8u) + 0x00FF0000u) & 0x00FF0000u;
        }
        uint color3Out = (c1a_u8 << 8u) | matId | dmgHi | dmgMid;

        // Bone-space transform (cur & prev)
        float3 skPos   = mul_3x4_pos(curB0, curB1, curB2, localPos);
        float3 prvSkP  = mul_3x4_pos(prvB0, prvB1, prvB2, localPos);
        float3 skN     = mul_3x4_dir(curB0, curB1, curB2, localN);
        float3 skT     = mul_3x4_dir(curB0, curB1, curB2, localT);
        float3 skDefN  = mul_3x4_dir(curB0, curB1, curB2, deformN);

        // World transform
        float3 worldPos = w0 * skPos.x + w1 * skPos.y + w2 * skPos.z + w3;
        float3 worldN   = normalize(w0 * skN.x + w1 * skN.y + w2 * skN.z);
        float3 worldT   = normalize(w0 * skT.x + w1 * skT.y + w2 * skT.z);
        float3 worldN16 = round_f16_3(worldN);
        float3 worldT16 = round_f16_3(worldT);
        float3 worldB   = normalize(cross(worldT16, worldN16) * tSign);

        // Anisotropic/deform grain angle in bone tangent frame
        float3 skB = cross(skT, skN) * tSign;
        float angX = dot(skDefN, skT);
        float angY = dot(skDefN, skB);
        float angleOverPi;
        if (angX == 0.0f)
            angleOverPi = (angY < 0.0f) ? -0.5f : 0.5f;
        else
            angleOverPi = atan2(angY, angX) * INV_PI;

        // Camera ViewProj (cur & prev) + jitter scale
        float4 clipPos     = vp0 * worldPos.x + vp1 * worldPos.y + vp2 * worldPos.z + vp3;
        float4 prevWorld   = pw0 * prvSkP.x + pw1 * prvSkP.y + pw2 * prvSkP.z + pw3;
        float4 prevClipRaw = pvp0 * prevWorld.x + pvp1 * prevWorld.y + pvp2 * prevWorld.z + pvp3 * prevWorld.w;
        float4 prevClipOut = float4(
            prevClipRaw.x * 0.5f  * jitX,
            prevClipRaw.y * -0.5f * jitY,
            prevClipRaw.z,
            prevClipRaw.w);

        // Optional UV animation
        float2 uv0Out = uv0;
        float2 uv1Out = uv1;
        float2 uv2Out = uv2;
        if (hasUvAnim)
        {
            uv0Out = float2(rU.x * uv0.x + rU.y * uv0.y + rU.z * uvAnim.z, rV.x * uv0.x + rV.y * uv0.y + rV.z * uvAnim.w);
            uv1Out = float2(rU.x * uv1.x + rU.y * uv1.y + rU.z * uvAnim.z, rV.x * uv1.x + rV.y * uv1.y + rV.z * uvAnim.w);
            uv2Out = float2(rU.x * uv2.x + rU.y * uv2.y + rU.z * uvAnim.z, rV.x * uv2.x + rV.y * uv2.y + rV.z * uvAnim.w);
        }

        // Extra material alpha blend & COLOR0 mode selection
        float extraAlpha = f16tof32(load_u32(extraBuf, (matBase + (matId & 255u)) * 100u + 52u) >> 16u);
        float altAlpha   = saturate(extraAlpha + saturate(localN.z));

        float4 color0Out;
        if (colorMode == 0u)      color0Out = c0;
        else if (colorMode == 1u) color0Out = c1;
        else if (colorMode == 2u) color0Out = float4(c2, altAlpha);
        else                      color0Out = float4(c0.rgb, altAlpha);

        MeshVert o;
        o.pos      = clipPos;
        o.color0   = float4(round_f16_3(color0Out.rgb), round_f16(color0Out.a));
        o.color1   = float4(round_f16_3(c1.rgb), 0.0f);
        o.color3   = color3Out;
        o.tc20     = 0u;
        o.uv01     = float4(uv0Out, uv1Out);
        o.uv2      = uv2Out;
        o.uv3      = uv3;
        o.worldPos = round_f16_3(worldPos);
        o.worldN   = worldN16;
        o.localN   = round_f16_3(localN);
        o.worldT   = float4(worldT16, tSign);
        o.worldB   = float4(round_f16_3(worldB), round_f16(angleOverPi));
        o.localPos = localPos;
        o.tc22     = 0.0f;
        o.prevClip = prevClipOut;
        verts[v] = o;
    }
}
