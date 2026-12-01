#ifndef AABB_H
#define AABB_H

#include <cstring>
#include <vector>
#include <array>

template <typename T1, typename T2 , typename T3>
auto AABB_2d(const T3 n, const T2* cells, const T1* v) {

    // If cells is null, we use index = j (linear access), 
    // otherwise we use index = cells[j]
    auto get_idx = [&](T3 j) { return ( cells ? cells[j] : j ) ; };

    auto update_bounds = [](auto cur_x, auto &x_max, auto &x_min) {
        if (cur_x > x_max) { x_max = cur_x;}
        else if (cur_x < x_min) {x_min = cur_x;}
    };
 
    // n: number of verteceis of the cell
    // AABB structure: {x_min, x_max, y_min, y_max}
    T3 i = get_idx(0);
    
    auto current_vertex = v[i] ;
    auto x_max = current_vertex.x ;
    auto x_min = x_max;
    auto y_max = current_vertex.y;
    auto y_min = y_max;

    for (T3 j = 1 ; j < n; ++j) {      
        
        current_vertex = v[(get_idx(j))] ;

        update_bounds ( current_vertex.x , x_max , x_min ) ;
        update_bounds ( current_vertex.y , y_max , y_min ) ;
       
    }

    using Scalar = decltype(x_min);
    return std::array<Scalar, 4>{x_min, y_min, x_max, y_max};
}

#endif