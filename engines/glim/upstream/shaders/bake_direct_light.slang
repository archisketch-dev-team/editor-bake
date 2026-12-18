#include "includes/core.slang"
#include "includes/sobol_burley.slang"

[[vk::push_constant]]
PushConstants Push;

struct PushConstants
{
    RayTracingData rt;

    uint texelCount;
    uint sampleIndex;
    uint sampleCount;
    uint mixed;

    float *lightmap;
    float rrEpsilon;
    uint pad1;

    Light *lights;
    uint lightsStart;
    uint lightsEnd;
};

static const float RR_MIN_PROBABILITY = 0.02;

// Upper estimate of the light one area / disc light gives a point (no shadow, cosine 1 inside its bounding sphere).
// 0 only when the whole light is behind the point's surface or the point is behind the light: then
// ShadeLightDirect gives 0 as well. Other light types: -1 (always traced, not summed).
float LightBound(Light light, float3 positionWS, float3 normalWS)
{
    LightType ty = light.Type();
    if (ty != LightType::Area && ty != LightType::Disc)
    {
        return -1.0;
    }
    float radius = ty == LightType::Area ? 0.5 * length(light.AreaOrCookieSize) : light.AreaOrCookieSize.x;
    float area = ty == LightType::Area ? light.AreaOrCookieSize.x * light.AreaOrCookieSize.y
                                       : float::getPi() * radius * radius;
    float3 toLight = light.position - positionWS;
    if (dot(-toLight, light.direction) <= 0.0 || dot(toLight, normalWS) <= -radius)
    {
        return 0.0;
    }
    float d2 = dot(toLight, toLight);
    float near2 = max(d2 - radius * radius, 0.25 * radius * radius + 1e-6);
    float smooth = light.extra.x > 0.0 ? d2 / (light.extra.x + d2) : 1.0;
    return Luminance(light.color) * area / near2 * max(smooth, 1e-3);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadID: SV_DispatchThreadID)
{
    uint index = threadID.x;

    if (index >= Push.texelCount)
    {
        return;
    }

    uint sampleIndex = Push.sampleIndex;
    uint sampleCount = Push.sampleCount;
    uint lightsStart = Push.lightsStart;
    uint lightsEnd = Push.lightsEnd;
    bool mixed = Push.mixed == 1;
    float sampleScale = 1.0 / float(sampleCount);

    float3 positionWS;
    float3 normalWS;
    float3 geometricNormalWS;
    uint3 indexing;
    ShadowTerminator terminator;
    CreateSample(index, sampleIndex, sampleCount, positionWS, normalWS, geometricNormalWS, indexing, terminator);

    float2 xiLight = SobolBurleySample2D(indexing.x, DIMENSION_LIGHT, indexing.y, indexing.z);

    float4 color = float4(0.0, 0.0, 0.0, 1.0);
    float3 throughput = float3(1.0);
    float4 dominantDirection = 0.0;
    SHProbeL2 sh = SHProbeL2::zero();

    Light *lights = Push.lights;

    // editor-bake-Vulkan: Russian roulette over weak area / disc lights. LightBound is a cheap estimate of the light a
    // texel can get from one light (0 only when no point of the light can reach it: exact). A light below
    // rrEpsilon of the texel's summed estimate is traced with probability p = bound / (rrEpsilon * sum) and its
    // result divided by p: the same expected value, a little more noise on weak lights only. 807 ceiling lights of
    // an office traced a shadow ray per texel, light and sample (BDCG 2026-12-11). rrEpsilon 0 = every light, as before.
    float rrEpsilon = Push.rrEpsilon;
    float boundSum = 0.0;
    if (rrEpsilon > 0.0)
    {
        for (uint lightIndex = lightsStart; lightIndex < lightsEnd; lightIndex++)
        {
            boundSum += max(LightBound(lights[lightIndex], positionWS, normalWS), 0.0);
        }
    }
    float rrLimit = rrEpsilon * boundSum;
    uint rrSeed = HashHPUint(index * 0x9E3779B9u ^ HashHPUint(sampleIndex + 0x632BE5ABu));

    for (uint lightIndex = lightsStart; lightIndex < lightsEnd; lightIndex++)
    {
        Light light = lights[lightIndex];
        float rrWeight = 1.0;
        if (rrEpsilon > 0.0)
        {
            float bound = LightBound(light, positionWS, normalWS);
            if (bound == 0.0)
            {
                continue;                       // no point of this light reaches the texel
            }
            if (bound > 0.0 && bound < rrLimit)
            {
                float p = max(bound / rrLimit, RR_MIN_PROBABILITY);
                float u = float(HashHPUint(rrSeed ^ (lightIndex * 0x85EBCA6Bu)) >> 8) * (1.0 / 16777216.0);
                if (u >= p)
                {
                    continue;
                }
                rrWeight = 1.0 / p;
            }
        }
        float3 L;
        float2 xi = DecorrelateSample2D(xiLight, lightIndex);
        float3 current = ShadeLightDirect(light, positionWS, normalWS, xi, throughput, L, false, terminator) * rrWeight;
        float NoL = saturate(dot(L, normalWS));
        color.rgb += current * NoL;
        dominantDirection.xyz += L * Luminance(current * NoL * sampleScale);
        AccumulateL1LightmapDirect(sh, current, L, normalWS);
    }

    ValidateSampleColor(color);

    float *lightmap = Push.lightmap;

    lightmap[index * 3 + 0] += color.x * sampleScale;
    lightmap[index * 3 + 1] += color.y * sampleScale;
    lightmap[index * 3 + 2] += color.z * sampleScale;

    if (!mixed)
    {
        if (LIGHTMAP_MODE == LightmapMode::CombinedSH)
        {
            float3 L0 = sh.sh[0].xyz * sampleScale;

            // write L0
            uint index = index + Push.texelCount;
            lightmap[index * 3 + 0] += L0.x;
            lightmap[index * 3 + 1] += L0.y;
            lightmap[index * 3 + 2] += L0.z;

            float3 combinedSH = EncodeCombinedSHL1(sh);
            combinedSH *= sampleScale;

            // write L1
            index += Push.texelCount;
            lightmap[index * 3 + 0] += combinedSH.x;
            lightmap[index * 3 + 1] += combinedSH.y;
            lightmap[index * 3 + 2] += combinedSH.z;
        }
        else if (LIGHTMAP_MODE == LightmapMode::DominantDirection)
        {
            uint index = index + Push.texelCount;
            lightmap[index * 3 + 0] += dominantDirection.x;
            lightmap[index * 3 + 1] += dominantDirection.y;
            lightmap[index * 3 + 2] += dominantDirection.z;
        }
    }
}
