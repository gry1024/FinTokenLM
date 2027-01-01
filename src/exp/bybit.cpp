// Stream the public spot CSV in its published order, preserving millisecond ties.
// Within-day IDs restart at 1. Emit monotonically increasing synthetic row indices.
#include <cstdio>
#include <cstring>
#include <charconv>
#include <cmath>
#include <stdexcept>

template<typename T> T take(const char*& p,const char* end){
    T value{};
    auto r=std::from_chars(p,end,value);
    if(r.ec!=std::errc{}||r.ptr==end||*r.ptr!=',')throw std::runtime_error("invalid CSV");
    p=r.ptr+1;
    return value;
}
int main(){
    char line[512],buf[256];
    long long prev=0,last=0,id=0,day=0;
    while(std::fgets(line,sizeof(line),stdin)){
        if(!std::strncmp(line,"id,timestamp,price,volume,side",30)){
            prev=0;day=0;continue;
        }
        const char* p=line;auto end=p+std::strlen(line);
        auto n=take<long long>(p,end);
        auto t=take<long long>(p,end);
        auto price=take<double>(p,end);
        auto qty=take<double>(p,end);
        if(!day) day=t/86400000;
        if(n!=prev+1||t<last||t/86400000!=day||price<=0||qty<=0){
            std::fprintf(stderr,"order error n=%lld prev=%lld t=%lld last=%lld\n",n,prev,t,last);return 2;
        }
        bool sell=!std::strncmp(p,"sell",4);
        if(!sell && std::strncmp(p,"buy",3))return 3;
        char* q=buf;
        q=std::to_chars(q,buf+256,++id).ptr;*q++=',';
        for(double v:{price,qty,price*qty}){q=std::to_chars(q,buf+256,v).ptr;*q++=',';}
        q=std::to_chars(q,buf+256,t*1000).ptr;*q++=',';*q++=sell?'T':'F';*q++='\n';
        if(std::fwrite(buf,1,q-buf,stdout)!=size_t(q-buf))return 4;
        last=t;prev=n;
    }
    return last?0:1;
}
