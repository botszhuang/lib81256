#ifndef PIC_CLASS_CHECK_CHECK_H
#define PIC_CLASS_CHECK_CHECK_H

#include "class.h"

namespace pic::check {

template <typename T1>
void core_size(const doggo_pipi<T1>& sim);

template <typename T1>
void particle_profile(doggo_pipi<T1>& sim);

template <typename T1>
void net_charge(const doggo_pipi<T1>& sim);

} // namespace pic::check

#endif // PIC_CLASS_CHECK_CHECK_H
