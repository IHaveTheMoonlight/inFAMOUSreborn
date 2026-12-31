/*
 * ps3recomp - D3D12 Built-in Shaders
 *
 * Pre-compiled HLSL shaders for basic rendering before RSX shader
 * translation is implemented. These handle:
 *   - Vertex position + color passthrough
 *   - Solid color fill
 *   - Textured quad (for framebuffer display)
 *
 * In the future, RSX vertex/fragment programs will be translated to
 * HLSL at runtime. These built-in shaders serve as fallbacks and
 * for debug visualization.
 */

#ifndef PS3RECOMP_RSX_D3D12_SHADERS_H
#define PS3RECOMP_RSX_D3D12_SHADERS_H

/* ---------------------------------------------------------------------------
 * Basic vertex-colored shader (position + color passthrough)
 *
 * Vertex input:  float3 POSITION, float4 COLOR
 * Pixel output:  float4 color
 * -----------------------------------------------------------------------*/

static const char s_vs_basic_hlsl[] =
    "struct VSInput{float3 position:POSITION;float4 color:COLOR;};struct VSOutput{float4 position:SV_"
    "POSITION;float4 color:COLOR;};VSOutput main(VSInput input){VSOutput output;output.position=float"
    "4(input.position,1.0);output.color=input.color;return output;}";

static const char s_ps_basic_hlsl[] =
    "struct PSInput{float4 color:COLOR;};float4 main(PSInput input):SV_TARGET{return input.color;}";

/* ---------------------------------------------------------------------------
 * Solid color fill shader (no vertex attributes needed)
 *
 * Uses a constant buffer for the fill color.
 * -----------------------------------------------------------------------*/

/* Full-screen triangle trick: 3 vertices cover the entire screen.
 * The bit tests select the -1 / 3 corner directly, avoiding int-to-float
 * conversion and multiply-add per axis. */
static const char s_vs_solid_hlsl[] =
    "float4 main(uint vertexID:SV_VertexID):SV_POSITION{return float4(((vertexID&1u)!=0u)?3.0:-1.0,(("
    "vertexID&2u)!=0u)?3.0:-1.0,0.0,1.0);}";

static const char s_ps_solid_hlsl[] =
    "cbuffer Constants:register(b0){float4 fillColor;};float4 main():SV_TARGET{return fillColor;}";

/* ---------------------------------------------------------------------------
 * Textured quad shader (for framebuffer display)
 *
 * Vertex input: float2 POSITION, float2 TEXCOORD
 * Samples from texture at register t0
 * -----------------------------------------------------------------------*/

static const char s_vs_textured_hlsl[] =
    "struct VSInput{float2 position:POSITION;float2 texcoord:TEXCOORD;};struct VSOutput{float4 positi"
    "on:SV_POSITION;float2 texcoord:TEXCOORD;};VSOutput main(VSInput input){VSOutput output;output.po"
    "sition=float4(input.position,0.0,1.0);output.texcoord=input.texcoord;return output;}";

static const char s_ps_textured_hlsl[] =
    "Texture2D tex0:register(t0);SamplerState samp0:register(s0);struct PSInput{float2 texcoord:TEXCO"
    "ORD;};float4 main(PSInput input):SV_TARGET{return tex0.Sample(samp0,input.texcoord);}";

#endif /* PS3RECOMP_RSX_D3D12_SHADERS_H */
