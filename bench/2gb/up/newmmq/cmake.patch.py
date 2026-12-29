import sys
p=sys.argv[1]+"/cmake/strata_fourgbvram.cmake"; s=open(p).read()
a="  if(STRATA_FOURGBVRAM_MMQ)\n"; assert s.count(a)==1 and "STRATA_MMQ_LLAMA_DIR" not in s
s=s.replace(a,'''  if(STRATA_FOURGBVRAM_MMQ AND STRATA_MMQ_LLAMA_DIR AND NOT STRATA_ENABLE_HIP)
    # The prompt kernels of another llama.cpp than the engines' pin (src/fourgbvram/mmq_llama.cu); ggml-base stays the pin's
    set(_strata_ml ${STRATA_MMQ_LLAMA_DIR}/ggml)
    set(_strata_ml_cuda ${_strata_ml}/src/ggml-cuda)
    set(_strata_ml_src "")
    foreach(_t q4_0 q4_1 q5_0 q5_1 q8_0 q2_k q3_k q4_k q5_k q6_k iq1_s iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs)
      list(APPEND _strata_ml_src ${_strata_ml_cuda}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    add_library(strata_fourgbvram_mmq STATIC src/fourgbvram/mmq_llama.cu src/fourgbvram/fattn.cu ${_strata_ml_cuda}/quantize.cu ${_strata_ml_src})
    target_include_directories(strata_fourgbvram_mmq PRIVATE ${_strata_ml}/include ${_strata_ml}/src ${_strata_ml_cuda} ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(strata_fourgbvram_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    set_source_files_properties(src/fourgbvram/fattn.cu PROPERTIES COMPILE_DEFINITIONS STRATA_FOURGBVRAM_OWN=1)
    target_link_libraries(strata_fourgbvram_mmq PUBLIC ggml-base ${_strata_gpu_runtime_target})
  elseif(STRATA_FOURGBVRAM_MMQ)
'''); open(p,"w").write(s)
