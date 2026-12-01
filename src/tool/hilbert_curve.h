#ifndef HILBERT_CURVE_VALUE_C_H
#define HILBERT_CURVE_VALUE_C_H

#include <cstdlib>

template <typename T1>
T1 hilbert_curve_value(const unsigned int n, T1 x, T1 y) {
    
    T1 curr_X , curr_Y , next_x , next_y ;
    T1 rot_X , rot_Y ;
    T1 trans_X , trans_Y ;
    T1 x_ry_0 , x_ry_1 ;
    T1 y_ry_0 , y_ry_1 ;
    T1 s_minus_1 ;
    T1 d = 0;
    for (int i = n - 1; i >= 0; --i) {
        T1 s = 1ULL << i;
        T1 rx = (x & s) > 0;
        T1 ry = (y & s) > 0;
        d += s * s * ((3 * rx) ^ ry);
        
        s_minus_1 = s -1 ;
        curr_X = x ;
        curr_Y = y ;

        rot_X = s_minus_1 - curr_Y ;
        rot_Y = s_minus_1 - curr_X ;
        
        trans_X = curr_X - s ;
        trans_Y = curr_Y - s ;

        x_ry_0 = ( rx == 1 ) ? rot_X : curr_Y ;
        x_ry_1 = ( rx == 1 ) ? trans_X : curr_X ;

        y_ry_0 = ( rx == 1 ) ? rot_Y : curr_X ;
        y_ry_1 = ( rx == 1 ) ? trans_Y : curr_Y ;

        next_x = ( ry == 0 ) ? x_ry_0 : x_ry_1 ;       
        next_y = ( ry == 0 ) ? y_ry_0 : y_ry_1 ;         

        x = next_x ;
        y = next_y ;
    }
    return d;
}

#endif