# 改进模块(对应的论文链接均在py文件头部,模块结构图和简介在engine/extre_module/module_images)

- engine/extre_module/custom_nn/attention 

    1. engine/extre_module/custom_nn/attention/SEAM.py
    2. CVPR2021|engine/extre_module/custom_nn/attention/ca.py
    3. ICASSP2023|engine/extre_module/custom_nn/attention/ema.py
    4. ICML2021|engine/extre_module/custom_nn/attention/simam.py
    5. ICCV2023|engine/extre_module/custom_nn/attention/lsk.py
    6. WACV2024|engine/extre_module/custom_nn/attention/DeformableLKA.py
    7. engine/extre_module/custom_nn/attention/mlca.py
    8. BIBM2024|engine/extre_module/custom_nn/attention/FSA.py
    9. AAAI2025|engine/extre_module/custom_nn/attention/CDFA.py
    10. TGRS2025|engine/extre_module/custom_nn/attention/MCA.py
    11. CVPR2025|engine/extre_module/custom_nn/attention/CASAB.py 
    12. NN2025|engine/extre_module/custom_nn/attention/KSFA.py
    13. TPAMI2025|engine/extre_module/custom_nn/attention/GQL.py
    14. TGRS2025|engine/extre_module/custom_nn/attention/ACA.py
    15. TGRS2025|engine/extre_module/custom_nn/attention/DHPF.py
    16. TGRS2025|engine/extre_module/custom_nn/attention/ACAB.py
    17. 自研模块|engine/extre_module/custom_nn/attention/FSDA.py

- engine/extre_module/custom_nn/block

    1. engine/extre_module/custom_nn/block/RepHMS.py
    2. 自研模块|engine/extre_module/custom_nn/block/rgcspelan.py
    3. TPAMI2025|engine/extre_module/custom_nn/block/MANet.py
    4. 自研模块｜engine/extre_module/custom_nn/block/CBIMS.py

- engine/extre_module/custom_nn/conv_module

    1. CVPR2021|engine/extre_module/custom_nn/conv_module/dbb.py
    2. IEEETIP2024|engine/extre_module/custom_nn/conv_module/deconv.py
    3. ICCV2023|engine/extre_module/custom_nn/conv_module/dynamic_snake_conv.py
    4. CVPR2023|engine/extre_module/custom_nn/conv_module/pconv.py
    5. AAAI2025|engine/extre_module/custom_nn/conv_module/psconv.py
    6. CVPR2025|engine/extre_module/custom_nn/conv_module/ShiftwiseConv.py
    7. engine/extre_module/custom_nn/conv_module/wdbb.py
    8. engine/extre_module/custom_nn/conv_module/deepdbb.py
    9. ECCV2024|engine/extre_module/custom_nn/conv_module/wtconv2d.py
    10. CVPR2023|engine/extre_module/custom_nn/conv_module/ScConv.py
    11. engine/extre_module/custom_nn/conv_module/dcnv2.py
    12. CVPR2024|engine/extre_module/custom_nn/conv_module/DilatedReparamConv.py
    13. engine/extre_module/custom_nn/conv_module/gConv.py
    14. CVPR2024|engine/extre_module/custom_nn/conv_module/IDWC.py
    15. engine/extre_module/custom_nn/conv_module/DSA.py
    16. CVPR2025|engine/extre_module/custom_nn/conv_module/FDConv.py
    17. CVPR2023|engine/extre_module/custom_nn/conv_module/dcnv3.py
    18. CVPR2024|engine/extre_module/custom_nn/conv_module/dcnv4.py
    19. CVPR2024|engine/extre_module/custom_nn/conv_module/DynamicConv.py
    20. CVPR2024|engine/extre_module/custom_nn/conv_module/FADC.py
    21. CVPR2023|engine/extre_module/custom_nn/conv_module/SMPConv.py
    22. MIA2025|engine/extre_module/custom_nn/conv_module/FourierConv.py
    23. CVPR2024|engine/extre_module/custom_nn/conv_module/SFSConv.py
    24. ICCV2025|engine/extre_module/custom_nn/conv_module/MBRConv.py
    25. ICCV2025|engine/extre_module/custom_nn/conv_module/ConvAttn.py
    26. ICCV2025|engine/extre_module/custom_nn/conv_module/Converse2D.py
    27. CVPR2025|engine/extre_module/custom_nn/conv_module/gcconv.py
    28. ACCV2024|engine/extre_module/custom_nn/conv_module/RMBC.py
    29. CVPR2026|engine/extre_module/custom_nn/conv_module/DEGConv.py
    30. TGRS2026|engine/extre_module/custom_nn/conv_module/CKConv.py
    31. 自研模块｜engine/extre_module/custom_nn/conv_module/AGIDWC.py
    32. 自研模块｜engine/extre_module/custom_nn/conv_module/MSIDWC.py
    33. ICML2026|engine/extre_module/custom_nn/conv_module/PolyConv.py
    34. 自研模块｜engine/extre_module/custom_nn/conv_module/FAKConv.py
    35. TGRS2026|engine/extre_module/custom_nn/conv_module/EDDConv.py
    36. WACV2026|engine/extre_module/custom_nn/conv_module/SimConv.py

- engine/extre_module/custom_nn/upsample

    1. CVPR2024|engine/extre_module/custom_nn/upsample/eucb.py
    2. CVPR2024|engine/extre_module/custom_nn/upsample/eucb_sc.py
    3. engine/extre_module/custom_nn/upsample/WaveletUnPool.py
    4. ICCV2019|engine/extre_module/custom_nn/upsample/CARAFE.py
    5. ICCV2023|engine/extre_module/custom_nn/upsample/DySample.py
    6. ICCV2025|engine/extre_module/custom_nn/upsample/Converse2D_Up.py
    7. CVPR2025|engine/extre_module/custom_nn/upsample/DSUB.py
    8. 自研模块｜engine/extre_module/custom_nn/upsample/FEUCB.py
    9. 自研模块｜engine/extre_module/custom_nn/upsample/DOGEUCB.py

- engine/extre_module/custom_nn/downsample

    1. IEEETIP2020|engine/extre_module/custom_nn/downsample/gcnet.py
    2. 自研模块|engine/extre_module/custom_nn/downsample/lawds.py 
    3. engine/extre_module/custom_nn/downsample/WaveletPool.py
    4. engine/extre_module/custom_nn/downsample/ADown.py
    5. engine/extre_module/custom_nn/downsample/YOLOV7Down.py
    6. engine/extre_module/custom_nn/downsample/SPDConv.py
    7. engine/extre_module/custom_nn/downsample/HWD.py
    8. engine/extre_module/custom_nn/downsample/DRFD.py
    9. TGRS2025|engine/extre_module/custom_nn/conv_module/FSConv.py
    10. 自研模块|engine/extre_module/custom_nn/downsample/FSCGD.py
    11. TGRS2026|engine/extre_module/custom_nn/downsample/MSAD.py
    12. CVPR2026|engine/extre_module/custom_nn/downsample/WaveletDownsample.py

- engine/extre_module/custom_nn/stem

    1. engine/extre_module/custom_nn/stem/SRFD.py
    2. engine/extre_module/custom_nn/stem/LoG.py
    3. ICCV2023|engine/extre_module/custom_nn/stem/RepStem.py
    4. 自研模块｜engine/extre_module/custom_nn/stem/ODALStem.py
    5. 自研模块｜engine/extre_module/custom_nn/stem/DPAS.py
    6. 自研模块｜engine/extre_module/custom_nn/stem/WGFS.py

- engine/extre_module/custom_nn/featurefusion

    1. 自研模块|engine/extre_module/custom_nn/featurefusion/cgfm.py
    2. BMVC2024|engine/extre_module/custom_nn/featurefusion/msga.py
    3. CVPR2024|engine/extre_module/custom_nn/featurefusion/mfm.py
    4. IEEETIP2023|engine/extre_module/custom_nn/featurefusion/CSFCN.py
    5. BIBM2024|engine/extre_module/custom_nn/featurefusion/mpca.py
    6. ACMMM2024|engine/extre_module/custom_nn/featurefusion/wfu.py
    7. CVPR2025|engine/extre_module/custom_nn/featurefusion/GDSAFusion.py
    8. engine/extre_module/custom_nn/featurefusion/PST.py
    9. TGRS2025|engine/extre_module/custom_nn/featurefusion/MSAM.py
    10. INFFUS2025|engine/extre_module/custom_nn/featurefusion/DPCF.py
    11. CVRP2025|engine/extre_module/custom_nn/featurefusion/LCA.py
    12. TGRS2025|engine/extre_module/custom_nn/featurefusion/HFFE.py
    13. TGRS2025|engine/extre_module/custom_nn/featurefusion/MFPM.py
    14. TGRS2025|engine/extre_module/custom_nn/featurefusion/ERM.py
    15. TIP2025|engine/extre_module/custom_nn/featurefusion/CAFM.py
    16. 自研模块｜engine/extre_module/custom_nn/featurefusion/DAF.py
    17. CVPR2026|engine/extre_module/custom_nn/featurefusion/SFSFusion.py
    18. CVPR2026｜engine/extre_module/custom_nn/featurefusion/FAAFusion.py
    19. PR2026|engine/extre_module/custom_nn/featurefusion/HAFFormer.py
    20. 自研模块｜engine/extre_module/custom_nn/featurefusion/LowFrequencyFeatureFusion.py
    21. 自研模块｜engine/extre_module/custom_nn/featurefusion/DCGRM.py
    22. 自研模块｜engine/extre_module/custom_nn/featurefusion/MSCRM.py
    23. TPAMI2025|engine/extre_module/custom_nn/featurefusion/LPRM.py
    24. TCSVT2026|engine/extre_module/custom_nn/featurefusion/MAFusion.py
    25. TGRS2026|engine/extre_module/custom_nn/featurefusion/CFDM.py
    26. TGRS2026|engine/extre_module/custom_nn/featurefusion/WFAM.py
    27. ECCV2026|engine/extre_module/custom_nn/featurefusion/SCAGate.py

- engine/extre_module/custom_nn/module

    1. AAAI2025|engine/extre_module/custom_nn/module/APBottleneck.py
    2. CVPR2025|engine/extre_module/custom_nn/module/efficientVIM.py
    3. CVPR2023|engine/extre_module/custom_nn/module/fasterblock.py
    4. CVPR2024|engine/extre_module/custom_nn/module/starblock.py
    5. engine/extre_module/custom_nn/module/DWR.py
    6. CVPR2024|engine/extre_module/custom_nn/module/UniRepLKBlock.py
    7. CVPR2025|engine/extre_module/custom_nn/module/mambaout.py
    8. AAAI2024|engine/extre_module/custom_nn/module/DynamicFilter.py
    9. engine/extre_module/custom_nn/module/StripBlock.py
    10. TGRS2024|engine/extre_module/custom_nn/module/elgca.py
    11. CVPR2024|engine/extre_module/custom_nn/module/LEGM.py
    12. ICCV2023|engine/extre_module/custom_nn/module/iRMB.py
    13. TPAMI2025|engine/extre_module/custom_nn/module/MSBlock.py
    14. ICLR2024|engine/extre_module/custom_nn/module/FATBlock.py
    15. CVPR2024|engine/extre_module/custom_nn/module/MSCB.py
    16. engine/extre_module/custom_nn/module/LEGBlock.py
    17. engine/extre_module/custom_nn/module/GLSA.py
    18. CVPR2025|engine/extre_module/custom_nn/module/RCB.py
    19. ECCV2024|engine/extre_module/custom_nn/module/JDPM.py
    20. CVPR2025|engine/extre_module/custom_nn/module/vHeat.py
    21. CVPR2025|engine/extre_module/custom_nn/module/EBlock.py
    22. CVPR2025|engine/extre_module/custom_nn/module/DBlock.py
    23. ECCV2024|engine/extre_module/custom_nn/module/FMB.py
    24. CVPR2024|engine/extre_module/custom_nn/module/IDWB.py
    25. ECCV2022|engine/extre_module/custom_nn/module/LFE.py
    26. AAAI2025|engine/extre_module/custom_nn/module/FCM.py
    27. CVPR2024|engine/extre_module/custom_nn/module/RepViTBlock.py
    28. CVPR2024|engine/extre_module/custom_nn/module/PKIModule.py
    29. CVPR2024|engine/extre_module/custom_nn/module/camixer.py
    30. ICCV2025|engine/extre_module/custom_nn/module/ESC.py
    31. CVPR2025|engine/extre_module/custom_nn/module/nnWNet.py
    32. TGRS2025|engine/extre_module/custom_nn/module/ARF.py
    33. AAAI2024|engine/extre_module/custom_nn/module/CFBlock.py
    34. IJCV2024|engine/extre_module/custom_nn/module/FMA.py
    35. engine/extre_module/custom_nn/module/LWGA.py
    36. TGRS2025|engine/extre_module/custom_nn/module/CSSC.py
    37. TGRS2025|engine/extre_module/custom_nn/module/CNCM.py
    38. ICCV2025|engine/extre_module/custom_nn/module/HFRB.py
    39. ICIP2025|engine/extre_module/custom_nn/module/EVA.py
    40. CVPR2025|engine/extre_module/custom_nn/module/IEL.py
    41. MICCAI2023|engine/extre_module/custom_nn/module/MFEBlock.py
    42. AAAI2026|engine/extre_module/custom_nn/module/PartialNetBlock.py
    43. TGRS2025|engine/extre_module/custom_nn/module/DRG.py
    44. engine/extre_module/custom_nn/module/Wave2D.py
    45. TGRS2025|engine/extre_module/custom_nn/module/GLGM.py
    46. TGRS2025|engine/extre_module/custom_nn/module/MAC.py
    47. AAAI2026|engine/extre_module/custom_nn/module/SPJFB.py
    48. 自研模块｜engine/extre_module/custom_nn/module/FasterCGABlock.py
    49. CVPR2026|engine/extre_module/custom_nn/module/sparse_mamba_block.py
    50. CVPR2026|engine/extre_module/custom_nn/module/MSInit.py
    51. CVPR2026|engine/extre_module/custom_nn/module/PFG.py
    52. CVPR2026|engine/extre_module/custom_nn/module/LFP.py
    53. 自研模块|engine/extre_module/custom_nn/module/AMSI.py
    54. 自研模块|engine/extre_module/custom_nn/module/CMSI.py
    55. 自研模块|engine/extre_module/custom_nn/module/FMSI.py
    56. 自研模块|engine/extre_module/custom_nn/module/HPFGA.py
    57. 自研模块|engine/extre_module/custom_nn/module/DPFGA.py
    58. 自研模块|engine/extre_module/custom_nn/module/HOIE.py
    59. 自研模块|engine/extre_module/custom_nn/module/ADIE.py
    60. 自研模块|engine/extre_module/custom_nn/module/CSIE.py
    61. TGRS2025|engine/extre_module/custom_nn/module/DSEBlock.py
    62. TGRS2025|engine/extre_module/custom_nn/module/LaSEA.py
    63. CVPR2026|engine/extre_module/custom_nn/module/SFEB.py
    64. TIP2026|engine/extre_module/custom_nn/module/FourierSR.py
    65. CVPR2026｜engine/extre_module/custom_nn/module/FrequencyCM.py
    66. AAAI2026|engine/extre_module/custom_nn/module/RFGM.py
    67. CVPR2026｜engine/extre_module/custom_nn/module/IRA.py
    68. TGRS2026|engine/extre_module/custom_nn/module/DMSSP.py
    69. ECCV2026｜engine/extre_module/custom_nn/module/PKIBlockV2.py
    70. 自研模块｜engine/extre_module/custom_nn/module/BCIM.py
    71. 自研模块｜engine/extre_module/custom_nn/module/DGCM.py
    72. 自研模块｜engine/extre_module/custom_nn/module/EFCM.py
    73. ICML2026|engine/extre_module/custom_nn/module/AMCM.py

- engine/extre_module/custom_nn/neck

    1. 自研模块|engine/extre_module/custom_nn/neck/FDPN.py(里面有三个自研模块FocusFeature、DynamicFrequencyFocusFeature、AlignmentGuidedFocusFeature)

- engine/extre_module/custom_nn/neck_module

    1. TPAMI2025|engine/extre_module/custom_nn/neck_module/HyperCompute.py
    2. engine/extre_module/custom_nn/neck_module/HyperACE.py
    3. engine/extre_module/custom_nn/neck_module/GoldYOLO.py
    4. AAAI2025|engine/extre_module/custom_nn/neck_module/HS_FPN.py
    5. engine/extre_module/custom_nn/neck_module/ASF.py
    6. engine/extre_module/custom_nn/neck_module/CTrans.py
    7. PR2026|engine/extre_module/custom_nn/neck_module/A3FPN.py

- engine/extre_module/custom_nn/norm

    1. ICML2024|engine/extre_module/custom_nn/transformer/repbn.py
    2. CVPR2025|engine/extre_module/custom_nn/transformer/dyt.py
    3. engine/extre_module/custom_nn/norm/derf.py

- engine/extre_module/custom_nn/transformer

    1. ICLR2025|engine/extre_module/custom_nn/transformer/PolaLinearAttention.py
    2. CVPR2023|engine/extre_module/custom_nn/transformer/biformer.py
    3. CVPR2023|engine/extre_module/custom_nn/transformer/CascadedGroupAttention.py
    4. CVPR2022|engine/extre_module/custom_nn/transformer/DAttention.py
    5. ICLR2022|engine/extre_module/custom_nn/transformer/DPBAttention.py
    6. CVPR2024|engine/extre_module/custom_nn/transformer/AdaptiveSparseSA.py
    7. engine/extre_module/custom_nn/transformer/GSA.py
    8. engine/extre_module/custom_nn/transformer/RSA.py
    9. ECCV2024|engine/extre_module/custom_nn/transformer/FSSA.py
    10. AAAI2025|engine/extre_module/custom_nn/transformer/DilatedGCSA.py
    11. AAAI2025|engine/extre_module/custom_nn/transformer/DilatedMWSA.py
    12. CVPR2024|engine/extre_module/custom_nn/transformer/SHSA.py
    13. IJCAI2024|engine/extre_module/custom_nn/transformer/CTA.py
    14. IJCAI2024|engine/extre_module/custom_nn/transformer/SFA.py
    15. engine/extre_module/custom_nn/transformer/MSLA.py
    16. ACMMM2025|engine/extre_module/custom_nn/transformer/CPIA_SA.py
    17. NN2025|engine/extre_module/custom_nn/transformer/TokenSelectAttention.py
    18. CVPR2025|engine/extre_module/custom_nn/transformer/TAB.py
    19. TPAMI2025|engine/extre_module/custom_nn/transformer/LRSA.py
    20. ICCV2025|engine/extre_module/custom_nn/transformer/MALA.py
    21. ICML2023|engine/extre_module/custom_nn/transformer/MUA.py
    22. ACMMM2025|engine/extre_module/custom_nn/transformer/EGSA.py
    23. ACMMM2025|engine/extre_module/custom_nn/transformer/SWSA.py
    24. AAAI2026|engine/extre_module/custom_nn/transformer/DHOGSA.py
    25. NeurIPS2025|engine/extre_module/custom_nn/transformer/CBSA.py
    26. TGRS2025|engine/extre_module/custom_nn/transformer/DPWA.py
    27. TIP2025|engine/extre_module/custom_nn/transformer/DWM_MSA.py
    28. CVPR2026|engine/extre_module/custom_nn/transformer/BinaryAttention.py
    29. CVPR2025|engine/extre_module/custom_nn/transformer/wca.py
    30. 自研模块|engine/extre_module/custom_nn/transformer/ADHOGSA.py
    31. AAAI2026|engine/extre_module/custom_nn/transformer/CirculantAttention.py
    32. CVPR2026|engine/extre_module/custom_nn/transformer/WDAM.py
    33. TGRS2026｜engine/extre_module/custom_nn/transformer/GLCDM.py
    34. ICIP2026|engine/extre_module/custom_nn/transformer/SDTA.py
    35. CVPR2026F|engine/extre_module/custom_nn/transformer/SAA.py
    36. TGRS2026|engine/extre_module/custom_nn/transformer/MSAM.py
    37. TCSVT2026|engine/extre_module/custom_nn/transformer/ACE.py
    38. CVPR2026|engine/extre_module/custom_nn/transformer/SpatialEnhancedAttention.py
    39. CVPR2026|engine/extre_module/custom_nn/transformer/WACGA.py

- engine/extre_module/custom_nn/mlp

    1. CVPR2024|engine/extre_module/custom_nn/mlp/ConvolutionalGLU.py
    2. IJCAI2024|engine/extre_module/custom_nn/mlp/DFFN.py
    3. ICLR2024|engine/extre_module/custom_nn/mlp/FMFFN.py
    4. CVPR2024|engine/extre_module/custom_nn/mlp/FRFN.py
    5. ECCV2024|engine/extre_module/custom_nn/mlp/EFFN.py 
    6. WACV2025|engine/extre_module/custom_nn/mlp/SEFN.py
    7. ICLR2025|engine/extre_module/custom_nn/mlp/KAN.py
    8. CVPR2025|engine/extre_module/custom_nn/mlp/EDFFN.py
    9. ICVJ2024|engine/extre_module/custom_nn/mlp/DML.py
    10. AAAI2026|engine/extre_module/custom_nn/mlp/DIFF.py
    11. 自研模块|engine/extre_module/custom_nn/mlp/MCCG.py
    12. 自研模块|engine/extre_module/custom_nn/mlp/DSRG.py
    13. CVPR2026｜engine/extre_module/custom_nn/mlp/AFFN.py
    14. 自研模块｜engine/extre_module/custom_nn/mlp/MSAFFN.py
    15. 自研模块｜engine/extre_module/custom_nn/mlp/GLSFFN.py
    16. ICML2026|engine/extre_module/custom_nn/mlp/PolyMLP.py

- engine/extre_module/custom_nn/mamba

    1. AAAI2025|engine/extre_module/custom_nn/mamba/SS2D.py
    2. CVPR2025|engine/extre_module/custom_nn/mamba/ASSM.py
    3. CVPR2025|engine/extre_module/custom_nn/mamba/SAVSS.py
    4. CVPR2025|engine/extre_module/custom_nn/mamba/MobileMamba/mobilemamba.py
    5. CVPR2025|engine/extre_module/custom_nn/mamba/MaIR.py
    6. TGRS2025|engine/extre_module/custom_nn/mamba/GLVSS.py
    7. ICCV2025|engine/extre_module/custom_nn/mamba/VSSD.py
    8. ICCV2025|engine/extre_module/custom_nn/mamba/TinyViM.py
    9. INFFUS2025|engine/extre_module/custom_nn/mamba/CSI.py
    10. TIP2025|engine/extre_module/custom_nn/mamba/SFMB.py
    11. TGRS2025|engine/extre_module/custom_nn/mamba/GLSS.py
    12. TGRS2025|engine/extre_module/custom_nn/mamba/GLSS2D.py
    13. CVPR2026|engine/extre_module/custom_nn/mamba/TransMixer.py
    14. CVPR2026|engine/extre_module/custom_nn/mamba/sparse_state_space.py
    15. AAAI2026|engine/extre_module/custom_nn/mamba/GradMamba.py
    16. AAAI2026|engine/extre_module/custom_nn/mamba/PatchMamba.py

- engine/extre_module/custom_nn/moe

    1. engine/extre_module/custom_nn/moe/moe_module.py

- engine/extre_module/custom_nn/featurepreprocess

    1. TGRS2025|engine/extre_module/custom_nn/featurepreprocess/FAENet.py

- engine/extre_module/custom_nn/text_fusion

    1. 自研模块|engine/extre_module/custom_nn/text_fusion/DTPGC.py
    2. 自研模块|engine/extre_module/custom_nn/text_fusion/GAMSDG.py
    3. 自研模块|engine/extre_module/custom_nn/text_fusion/SCPGA.py

- iou
    
    - GIoU：https://arxiv.org/abs/1902.09630
    - DIoU / CIoU：https://arxiv.org/abs/1911.08287
    - EIoU (Focal and Efficient IoU)：https://arxiv.org/abs/2101.08158
    - SIoU：https://arxiv.org/abs/2205.12740
    - Shape-IoU：https://arxiv.org/abs/2312.17663
    - PIoU / PIoU2 (Powerful-IoU)：https://www.sciencedirect.com/science/article/abs/pii/S0893608023006640

- 积木模块,示例教程engine/extre_module/custom_nn/module/example.py

    1. YOLOV5|C3
    2. YOLOV8|C2f
    3. YOLO11|C3k2
    4. TPAMI2025|MANet
    5. TPAMI2024|MetaFormer_Block
    6. TPAMI2024+CVPR2025|MetaFormer_Mona
    7. TPAMI2024+CVPR2025+WACV2025|MetaFormer_SEFN
    8. TPAMI2024+CVPR2025+WACV2025|MetaFormer_Mona_SEFN

- 创新课程代码<标识着是那个课程中的代码，详细可以去看对应的课程视频>

    1. 顶会中的Partial创新思想课程|engine/extre_module/innovate/CVPR2020_GhostConv.py
    2. 顶会中的Partial创新思想课程|engine/extre_module/innovate/CVPR2023_PartialConv.py
    3. CVPR2025-MobileMamba中的Long-Range WTB-Mamba二次创新|engine/extre_module/innovate/CVPR2025_MobileMamba.py
    4. TGRS2025-HighFrequencyDirectionInjection创新思想课程|engine/extre_module/innovate/TGRS2025_HFDI.py