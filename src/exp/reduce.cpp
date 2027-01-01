// Stream the spot trades CSV. Emit additive, ordered event statistics every 15s.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cstdint>

template<typename T> T next(const char*& p) {
    T x{};
    auto r = std::from_chars(p, p+strlen(p), x);
    if(r.ec!=std::errc{} || *r.ptr!=',') { fprintf(stderr,"invalid trade\n"); exit(2); }
    p=r.ptr+1; return x;
}
int main() {
    // Some source archives repeat a prefix of a day. Only discard identical records.
    std::vector<std::string> recent(300000);
    size_t duplicates=0;
    char buf[512];
    double a[14]={}, prev=0, sign=0;
    int64_t prev_id=0, prev_t=0;
    auto flush=[&](){ if(a[5]) {if(fwrite(a,sizeof(a),1,stdout)!=1) exit(4);} };
    while(fgets(buf,sizeof(buf),stdin)) {
        const char* p=buf;
        auto id=next<int64_t>(p);
        double px=next<double>(p), qty=next<double>(p), v=next<double>(p);
        auto t=next<int64_t>(p);
        if (t>=1600000000000LL && t<2000000000000LL) t*=1000; // legacy spot ms
        double s=(*p=='T'||*p=='t')?-1:1;
        auto& record=recent[id % recent.size()];
        if(id<=prev_id && record==buf) {++duplicates; continue;}
        record=buf;
        if(id<=prev_id||t<prev_t||t<1600000000000000LL||!(px>0&&qty>0&&v>0)) {fprintf(stderr,"prev %ld %ld bad %s",prev_id,prev_t,buf);return 3;}
        int64_t k=t/15000000;
        if(k!=a[0]) {
            flush(); std::fill(a,a+14,0);
            a[0]=k; a[1]=a[2]=a[3]=px;
        }
        a[2]=std::max(a[2],px); a[3]=std::min(a[3],px); a[4]=px;
        a[5]++; a[6]+=v; a[7]+=s*v;
        a[8]+=std::abs(px-(prev?prev:px)); a[9]+=s==sign;
        a[10]+=v*(t%15000000)/15000000.; a[11]=std::max(a[11],v);
        if(prev_id && id!=prev_id+1) a[12]+=id-prev_id-1;
        a[13]=id;
        sign=s; prev=px; prev_id=id; prev_t=t;
    }
    if(duplicates) fprintf(stderr,"Identical records skipped: %zu\n",duplicates);
    flush(); return ferror(stdin)||!prev_id;
}
