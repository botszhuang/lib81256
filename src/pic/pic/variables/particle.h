#ifndef PIC_VARIABLES_PARTICLE_H
#define PIC_VARIABLES_PARTICLE_H

#include "helper/helper.h"

namespace pic::variable::init {

    template <typename T1>
    inline void particle_profile(args<T1> &a) {
        const auto &c0 = a.c0;
        a.p.emplace();
        particle_struct<T1> &particle = *a.p;
        unsigned int num_steps        = a.step;

        init_buffer_vec<T1>(particle.X, c0.X, num_steps, c0.PRINT_Particle_X);
        init_buffer_vec<T1>(particle.V, c0.V, num_steps, c0.PRINT_Particle_V);
        init_buffer_vec<T1>(particle.A, c0.A, num_steps, c0.PRINT_Particle_A);

        particle.d_X.resize(num_steps, 0);
        particle.d_V.resize(num_steps, 0);
        particle.d_A.resize(num_steps, 0);

        for (unsigned int s = 0; s < num_steps; ++s) {
            particle.d_X[s] = particle.X[s].d;
            particle.d_V[s] = particle.V[s].d;
            particle.d_A[s] = particle.A[s].d;

            record_buffer_events(particle.X[s], a);
            record_buffer_events(particle.V[s], a);
            record_buffer_events(particle.A[s], a);
        }

        init_d(particle.d_mass,   c0.mass);
        init_d(particle.d_charge, c0.charge);
        init_d(particle.d_q_m,    c0.q_m);
    }

} // namespace pic::variable::init

namespace pic::variable::free {

    template <typename T1>
    inline void particle_profile(args<T1> &a) {
        particle_struct<T1> &particle = *a.p;

        for (auto &v : particle.X) { free_buffer(v); }
        for (auto &v : particle.V) { free_buffer(v); }
        for (auto &v : particle.A) { free_buffer(v); }

        particle.X.clear();
        particle.V.clear();
        particle.A.clear();
        particle.d_X.clear();
        particle.d_V.clear();
        particle.d_A.clear();

        api::memFree(particle.d_mass);
        api::memFree(particle.d_charge);
        api::memFree(particle.d_q_m);
        particle.d_mass   = 0;
        particle.d_charge = 0;
        particle.d_q_m    = 0;

        a.p.reset();
    }

} // namespace pic::variable::free

#endif // PIC_VARIABLES_PARTICLE_H
