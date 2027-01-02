#include <metal_stdlib>
using namespace metal;

struct AnvilFrame {
    float2 resolution;
    float time;
    float dark;
};

vertex float4 anvilVertex(uint id [[vertex_id]]) {
    float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * 2.0f - 1.0f, 0.0f, 1.0f);
}

namespace anvil {
constant float floorY = -1.1f;

inline float join(float a, float b, float radius) {
    float h = max(radius - abs(a - b), 0.0f);
    return min(a, b) - 0.25f * h * h / radius;
}

// Chamfer each edge pair and corner before rounding the transitions.
inline float block(float3 point, float3 extent, float bevel, float radius) {
    float3 q = abs(point) - extent + radius;
    float3 edges = q + q.yzx;
    float cut = (max3(edges.x, edges.y, edges.z) + bevel) * 0.70710678f;
    cut = max(cut, (q.x + q.y + q.z + 2.0f * bevel) * 0.57735027f);
    float box = length(max(q, 0.0f)) + min(max3(q.x, q.y, q.z), 0.0f);
    return -join(-box, -cut, radius) - radius;
}

inline float distanceToAnvil(float3 p) {
    float deck = block(p - float3(-0.56f, 0.835f, 0), float3(1.30f, 0.205f, 0.58f), 0.023f, 0.041f);
    float foot = block(p - float3(-0.13f, -0.91f, 0), float3(1.23f, 0.19f, 0.79f), 0.039f, 0.063f);

    // Two circular undercuts meet a bowed front face and its mirrored back.
    float heel = 0.745f - length(float2(p.x + 1.55f, p.y + 0.107f));
    float throat = 0.55f - length(float2(p.x - 0.93f, p.y + 0.285f));
    float profile = -join(-max(heel, throat), 1.128f - abs(p.x + 0.346f), 0.17f);
    float x = p.x + 0.21f;
    float bow = p.y + 0.08f + x * (0.22f * rsqrt(0.16f + x * x + p.y * p.y) - 0.16f);
    float face = abs(p.z) - 0.409f - 0.21f * bow * bow;
    float waist = -join(join(-profile, -face, 0.26f), 0.755f - abs(p.y + 0.075f), 0.126f);

    // The horn tapers on both axes beneath a level crown.
    float t = -join(0.065f, 0.76f - p.x, 0.19f);
    float r = 0.335f - t * (0.172f + 0.077f * t);
    float horn = length(float2(p.y - 0.865f + r, 0.774f * p.z)) - r;
    horn = -join(-horn, 0.856f - abs(p.x - 1.084f), 0.143f);
    float head = join(join(waist, horn, 0.132f), deck, 0.109f);
    return join(head, foot, 0.155f);
}

inline float3 normalAt(float3 p, float pixel) {
    float2 k = float2(0.6f * pixel, -0.6f * pixel);
    return normalize(k.xyy * distanceToAnvil(p + k.xyy) + k.yyx * distanceToAnvil(p + k.yyx)
        + k.yxy * distanceToAnvil(p + k.yxy) + k.xxx * distanceToAnvil(p + k.xxx));
}

inline float3 studio(float3 r, float roughness, float x) {
    // The horizon wraps around the waist. Disperse the reflected key at its edges.
    float h = r.y + 0.21f - 0.12f * r.x;
    float3 sky = mix(float3(0.012f, 0.014f, 0.019f), float3(0.93f, 0.987f, 1.07f),
                     smoothstep(-0.10f, 0.24f, h));
    float offset = h + 0.065f;
    float width = 0.50f * roughness;
    float3 band = (offset + float3(-0.007f, 0.0f, 0.007f)) / width;
    float3 glint = exp2(-band * band) * (0.027f / width);
    float falloff = r.x - 0.23f;
    float focus = exp2(-7.0f * falloff * falloff);
    glint *= focus * (1.0f - smoothstep(0.03f, 0.45f, abs(x + 0.21f)));
    float box = smoothstep(0.53f, 0.74f + roughness, abs(r.x))
        * (1.0f - smoothstep(0.46f, 0.69f, abs(r.y - 0.16f)));
    float key = smoothstep(0.87f, 0.995f, dot(r, float3(-0.54f, 0.73f, -0.418f)));
    float wall = smoothstep(0.865f, 0.99f, dot(r, float3(-0.19f, -0.48f, 0.856f)));
    float3 glow = offset + float3(-0.019f, 0.0f, 0.019f);
    glint += (0.14f + 0.21f * focus) * exp2(-186.0f * glow * glow);
    sky *= 1.0f - 0.90f * smoothstep(0.33f, 0.79f, r.y - 0.5f * r.x);
    float lights = box * 1.65f + key * 2.5f + wall * 0.085f;
    return sky + glint + float3(0.915f, 0.962f, 1.0f) * lights;
}

inline float3 shade(float3 p, float3 eye, float dark, float3 n, float pixel) {
    float top = smoothstep(1.0f, 1.037f, p.y);
    float3 reflection = reflect(-eye, n);
    float3 r = normalize(reflection + p * 0.43f);
    float edge = max(smoothstep(0.52f, 0.65f, p.y), smoothstep(0.63f, 0.76f, -p.y));
    float3 incoming = studio(r, 0.024f + edge * 0.075f, p.x);
    incoming *= 1.0f - 0.72f * smoothstep(0.60f, 0.79f, p.y) * (1.0f - top);

    // Sweep the key across the striking face and the narrower front bevel.
    float phase = p.z * 89.0f + p.x * 0.31f;
    float grain = (sin(phase) + sin(0.637f * phase)) * (1.0f - smoothstep(1.5f, 3.11f, 89.0f * pixel / eye.y));
    float3 topAxis = (r.x - 0.072f + 0.8f * (r.y - 0.6f)) * 8.3f + float3(-0.08f, 0.0f, 0.08f);
    float sideAxis = (r.x - 0.31f - 0.74f * r.y) * 5.2f;
    float side = smoothstep(0.62f, 0.71f, p.y) * (1.0f - top) * saturate(n.z);
    incoming += float3(0.935f, 0.97f, 1.0f) * (0.43f * side / (1.0f + sideAxis * sideAxis));
    incoming *= mix(1.0f, 0.44f + 0.056f * grain + 4.5f / (1.0f + topAxis * topAxis), top);
    float3 metal = mix(float3(0.60f, 0.64f, 0.69f), float3(0.13f, 0.15f, 0.18f), top);
    float grazing = 1.0f - saturate(dot(n, eye));
    float3 fresnel = mix(metal, float3(1), powr(grazing, 5.0f));
    float occlusion = saturate(0.42f * distanceToAnvil(p + 0.12f * n) / 0.12f
                              + 0.58f * distanceToAnvil(p + 0.38f * n) / 0.38f);
    float3 light = incoming * fresnel * (0.24f + 0.76f * occlusion);
    light += float3(0.20f, 0.22f, 0.23f) * powr(grazing, 4.0f);
    // Darken the rim against white. Roll highlights off just below display white.
    light *= 1.0f - (1.0f - dark) * 0.8f * smoothstep(0.61f, 1.0f, grazing);
    return light * (0.83f * light + 0.09f) / (light * (0.74f * light + 0.48f) + 0.12f);
}

inline float3 backdrop(float3 p, float3 eye, float dark, float2 screen) {
    float2 ground = p.xz - eye.xz * ((p.y - floorY) / eye.y);
    float2 offset = ground + float2(0.13f, 0.0f);
    float edge = length(max(abs(offset) - float2(1.15f, 0.71f), 0.0f)) - 0.065f;
    float contact = exp2(-11.0f * max(edge, 0.0f));
    float2 shadow = (offset - float2(0.05f, -0.03f)) * float2(0.84f, 1.0f);
    float ambient = exp2(-1.45f * dot(shadow, shadow)) * smoothstep(0.0f, 0.5f, p.y + 1.5f);
    float3 floorLight = float3(1.0f - 0.54f * contact - 0.33f * ambient);
    float3 floorDark = float3(0.035f, 0.038f, 0.042f) * ambient * (1.0f - contact);
    float margin = smoothstep(0.76f, 0.99f, max(abs(screen.x), abs(screen.y)));
    return mix(mix(floorLight, floorDark, dark), float3(1.0f - dark), margin);
}
} // namespace anvil

fragment float4 anvilFragment(float4 position [[position]], constant AnvilFrame &frame [[buffer(0)]]) {
    using namespace anvil;
    float pixel = max(4.7f / frame.resolution.x, 3.16f / frame.resolution.y);
    float2 centered = position.xy - 0.5f * frame.resolution;
    float2 uv = centered * float2(pixel, -pixel) - float2(0.08f, 0.07f);
    float yaw = -0.41f + 0.14f * sin(0.46f * frame.time);
    float pitch = 0.29f + 0.035f * sin(0.33f * frame.time);
    float3 eye = float3(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch));
    float3 right = float3(cos(yaw), 0, -sin(yaw));
    float3 origin = right * uv.x + cross(eye, right) * uv.y;
    float3 background = backdrop(origin, eye, frame.dark, 2.0f * centered / frame.resolution);

    // An orthographic ray enters the sphere at +sqrt(span), then the enclosing box.
    float span = 2.28f * 2.28f - dot(uv, uv);
    if (span <= 0.0f) {
        return float4(background, 1);
    }
    float3 center = -origin / eye;
    float3 reach = float3(1.97f, 1.12f, 0.81f) / abs(eye);
    float3 near = center + reach;
    float3 far = center - reach;
    float start = min(sqrt(span), min3(near.x, near.y, near.z));
    float end = max3(far.x, far.y, far.z);
    // Keep near misses to filter the silhouette over one pixel.
    float3 p = origin + eye * start;
    float closest = 0.5f * pixel;
    float3 surface = p;
    for (int step = 0; step < 56 && start >= end; ++step) {
        float d = distanceToAnvil(p);
        surface = d < closest ? p : surface;
        closest = min(closest, d);
        if (d < 0.075f * pixel) {
            break;
        }
        start -= d;
        p -= eye * d;
    }
    if (closest >= 0.5f * pixel) {
        return float4(background, 1);
    }
    float3 n = normalAt(surface, pixel);
    float incidence = saturate(dot(n, eye));
    float coverage = saturate(0.5f - closest / pixel + min(36.0f, 0.28f / pixel) * incidence * incidence);
    return float4(mix(background, shade(surface, eye, frame.dark, n, pixel), coverage), 1);
}
