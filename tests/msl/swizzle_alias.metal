#include <metal_stdlib>
using namespace metal;
kernel void swzk(device float* o [[buffer(0)]]) {
    float4 v = float4(1,2,3,4);
    v.xy = v.yx;            
    o[0]=v.x;o[1]=v.y;o[2]=v.z;o[3]=v.w;
    float4 w = float4(1,2,3,4);
    w.xyz = w.yzx;          
    o[4]=w.x;o[5]=w.y;o[6]=w.z;o[7]=w.w;
    float4 u = float4(1,2,3,4);
    u.xy += u.yx;           // 3,3,3,4
    o[8]=u.x;o[9]=u.y;o[10]=u.z;o[11]=u.w;
    float4 q = float4(1,2,3,4);
    q.zw = q.xy * q.wz;     
    o[12]=q.x;o[13]=q.y;o[14]=q.z;o[15]=q.w;
    float4 r = float4(1,2,3,4);
    r.xy *= r.yx;           // (2,2)?? r.x=1*2=2, r.y=2*1=2
    r.zw -= 1;
    o[16]=r.x;o[17]=r.y;o[18]=r.z;o[19]=r.w;
    float4 s = float4(1,2,3,4);
    s.wzyx = s;             // 4,3,2,1
    o[20]=s.x;o[21]=s.y;o[22]=s.z;o[23]=s.w;
    float4 t = float4(1,2,3,4);
    t.x += t.y *= 2;        // t.y=4, t.x=5
    o[24]=t.x;o[25]=t.y;
}
