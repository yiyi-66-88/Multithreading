#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <sys/time.h>
#include <omp.h>
#include "hnswlib/hnswlib/hnswlib.h"
#include "flat_scan.h"
#include "wrapper.h" 
#include "IVF_PQ_Step4_OMP.h"

using namespace hnswlib;

template<typename T>
T *LoadData(std::string data_path, size_t& n, size_t& d) {
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);
    T* data = new T[n * d];
    int sz = sizeof(T);
    for(int i = 0; i < n; ++i){
        fin.read(((char*)data + i * d * sz), d * sz);
    }
    fin.close();
    return data;
}

int main(int argc, char *argv[]) {
    size_t test_number = 0, base_number = 0;
    size_t test_gt_d = 0, vecdim = 0;

    std::string data_path = "/anndata/"; 
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    
    test_number = 2000;
    const size_t k = 10;
    const unsigned long Converter = 1000 * 1000;
    
    size_t nprobe = 64; 
    size_t rerank_k = 400; 

    init_ivf_pq_s4(base, base_number, vecdim);

    auto warmup_results = search_ivf_pq_s4(base, test_query, base_number, 200, vecdim, k, nprobe, rerank_k);
    #pragma omp barrier 

    struct timeval val, newVal;
    gettimeofday(&val, NULL);
    
    auto batch_results = search_ivf_pq_s4(base, test_query, base_number, test_number, vecdim, k, nprobe, rerank_k);

    gettimeofday(&newVal, NULL);
    int64_t total_latency = (newVal.tv_sec * Converter + newVal.tv_usec) - (val.tv_sec * Converter + val.tv_usec);

    float avg_recall = 0;
    for(int i = 0; i < test_number; ++i) {
        std::set<uint32_t> gtset;
        for(int j = 0; j < k; ++j) { 
            gtset.insert(test_gt[j + i * test_gt_d]);
        }
        
        size_t acc = 0;
        auto& res = batch_results[i];
        while (!res.empty()) {   
            if(gtset.find(res.top().id) != gtset.end()) {
                ++acc;
            }
            res.pop();
        }
        avg_recall += (float)acc / k;
    }

    std::cout << "average recall: " << avg_recall / test_number << "\n";
    std::cout << "average latency (us): " << (float)total_latency / test_number << "\n";

    return 0;
}