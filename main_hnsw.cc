#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <sys/time.h>
#include <omp.h>
#include <cmath>
#include <algorithm>
#include "hnswalg_sq_SIMD.h"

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
    size_t k = 10;
    unsigned long Converter = 1000 * 1000;
    
    size_t M = 16;
    size_t ef_construction = 200;
    size_t ef_search = 50;

    float min_val = base[0];
    float max_val = base[0];
    for (size_t i = 0; i < base_number * vecdim; i++) {
        if (base[i] < min_val) min_val = base[i];
        if (base[i] > max_val) max_val = base[i];
    }

    float scale = (max_val - min_val) / 255.0f;
    uint8_t* sq_base = new uint8_t[base_number * vecdim];

    #pragma omp parallel for
    for (size_t i = 0; i < base_number; i++) {
        for (size_t j = 0; j < vecdim; j++) {
            float v = base[i * vecdim + j];
            int val = round((v - min_val) / scale);
            if (val < 0) val = 0;
            if (val > 255) val = 255;
            sq_base[i * vecdim + j] = (uint8_t)val;
        }
    }

    SQ8Space space(vecdim);
    hnswlib::HierarchicalNSW<float>* alg_hnsw = new hnswlib::HierarchicalNSW<float>(&space, base_number, M, ef_construction);

    for (size_t i = 0; i < base_number; i++) {
        alg_hnsw->addPoint(sq_base + i * vecdim, i);
    }

    alg_hnsw->setEf(ef_search);
    std::vector<std::priority_queue<std::pair<float, hnswlib::labeltype>>> batch_results(test_number);

    struct timeval val, newVal;
    gettimeofday(&val, NULL);

    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < test_number; i++) {
        const float* q = test_query + i * vecdim;
 
        std::vector<uint8_t> sq_query(vecdim);
        for (size_t j = 0; j < vecdim; j++) {
            int val = round((q[j] - min_val) / scale);
            if (val < 0) val = 0;
            if (val > 255) val = 255;
            sq_query[j] = (uint8_t)val;
        }

        batch_results[i] = alg_hnsw->searchKnn(sq_query.data(), k);
    }

    gettimeofday(&newVal, NULL);
    int64_t total_latency = (newVal.tv_sec * Converter + newVal.tv_usec) - (val.tv_sec * Converter + val.tv_usec);

    float avg_recall = 0;
    for(size_t i = 0; i < test_number; ++i) {
        std::set<uint32_t> gtset;
        for(size_t j = 0; j < k; ++j) { 
            gtset.insert(test_gt[j + i * test_gt_d]);
        }
        
        size_t acc = 0;
        auto& res = batch_results[i];
        while (!res.empty()) {   
            if(gtset.find(res.top().second) != gtset.end()) {
                ++acc;
            }
            res.pop();
        }
        avg_recall += (float)acc / k;
    }

    std::cout << "average recall: " << avg_recall / test_number << "\n";
    std::cout << "average latency (us): " << (float)total_latency / test_number << "\n";

    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    delete[] sq_base;
    delete alg_hnsw;

    return 0;
}