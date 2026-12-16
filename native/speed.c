/* Portable reference and AArch64 NEON. No allocation, fixed ADE20K stride. */
typedef unsigned char U8;
#ifdef __aarch64__
#include <arm_neon.h>
#endif
static float mag(float x){return x<0?-x:x;}

void blend_scores(const float *restrict src, float *restrict prev,
                  const U8 *motion, int points, int mode){
    for(int p=0;p<points;p++,src+=150,prev+=150){
        float a=.40f;
        if(mode!=1){
            float hi=src[0],next=-__FLT_MAX__;
            for(int i=1;i<150;i++){
                float v=src[i];
                if(v>hi){next=hi; hi=v;}
                else if(v>next)next=v;
            }
            float gap=4*(hi-next)/(mag(hi)+mag(next)+.0001f);
            a=(mode==3?.16f:.28f)+.24f*(gap>1?1:gap);
        }
        a+= (1-a)*(motion[p]>=90?1.f:motion[p]/90.f);
        int i=0;
#ifdef __aarch64__
        for(;i+4<=150;i+=4){
            float32x4_t h=vld1q_f32(prev+i);
            float32x4_t delta=vsubq_f32(vld1q_f32(src+i),h);
            vst1q_f32(prev+i,vfmaq_n_f32(h,delta,a));
        }
#endif
        for(;i<150;i++) prev[i]+=a*(src[i]-prev[i]);
    }
}

/* Blend, palette lookup and one-sided 2x2 outlines in one traversal. */
void draw_view(const U8 *image,const U8 *mask,const U8 *colors,
               U8 *out,int h,int w,int opacity,int edges){
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int k=y*w+x, n=3*k;
        int id=mask[k];
        if(edges && ((x && mask[k-1]!=id)||(y && mask[k-w]!=id)||
                       (x && y && mask[k-w-1]!=id))){
            out[n]=20;out[n+1]=16;out[n+2]=12;
        }else{
            for(int i=0;i<3;i++)
                out[n+i]=((100-opacity)*image[n+i]+opacity*colors[id*3+i]+50)/100;
        }
    }
}
