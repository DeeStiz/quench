#include <metal_stdlib>
using namespace metal;

struct Camera {
    float4 center, right, up, eye, viewport, offset;
};

struct Vertex {
    float4 position [[position]];
    float3 normal;
    float2 uv;
};

// The first float of an STL facet is only two-byte aligned on odd records.
float3 read3(device const ushort *p) {
    return as_type<float3>(uint3(p[0],p[2],p[4]) | (uint3(p[1],p[3],p[5]) << 16));
}

vertex Vertex surface(uint id [[vertex_id]], device const ushort *data [[buffer(0)]],
                      constant Camera &c [[buffer(1)]]) {
    device const ushort *f = data + 42 + id / 3 * 25;
    float3 p = (read3(f + 6 + id % 3 * 6) - c.center.xyz) * c.center.w;
    float3 n = read3(f);
    float2 xy = float2(dot(p,c.right.xyz),dot(p,c.up.xyz));
    float z = .5 - .4 * dot(p,c.eye.xyz);
    float3 normal = float3(dot(n,c.right.xyz), dot(n,c.up.xyz), dot(n,c.eye.xyz));
    return {float4(xy * c.viewport.xy + c.offset.xy, z, 1),normal,xy};
}

fragment float4 porcelain(Vertex in [[stage_in]], constant Camera &c [[buffer(1)]]) {
    float3 n = normalize(in.normal);
    if (n.z < 0) n = -n;
    float diffuse = saturate(dot(n,normalize(float3(-.45,.74,.54))));
    float gloss = pow(saturate(dot(n,normalize(float3(-.32,.43,.86)))),24.);
    float rim = pow(1.-saturate(n.z),3.);
    float3 clay = mix(float3(.065,.14,.24),float3(.65,.79,.93), .22 + .76*diffuse + .10*n.y);
    return float4(c.offset.z > 0 ? float3(.06,.2,.33) : clay + .13*gloss + .13*rim,1);
}

vertex Vertex canvas(uint id [[vertex_id]]) {
    float2 p = float2(id==1 ? 3 : -1, id==2 ? 3 : -1);
    return {float4(p,.998,1),float3(0),p};
}

fragment float4 backdrop(Vertex in [[stage_in]], constant Camera &c [[buffer(1)]]) {
    float2 xy = (in.uv - c.offset.xy) / c.viewport.xy;
    float3 color = mix(float3(.73,.79,.84),float3(.92,.94,.96),in.uv.y*.5+.5);
    float3 dir = c.eye.xyz;
    if (dir.z > .01) {
        float3 pt = xy.x*c.right.xyz + xy.y*c.up.xyz;
        pt -= dir*(pt.z+c.viewport.z)/dir.z;
        float2 g = pt.xy * 5.;
        float2 d = abs(fract(g-.5)-.5)/max(fwidth(g),float2(.001));
        float falloff = exp(-.5*dot(pt.xy,pt.xy));
        color -= .105 * falloff * (1.-saturate(min(d.x,d.y)));
        float2 radius = pt.xy / (c.offset.w + .15);
        color -= .19*exp(-1.85*dot(radius,radius));
    }
    return float4(color,1);
}
