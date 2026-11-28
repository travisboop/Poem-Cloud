**图 1｜模型整体架构。** (a) 全诗与逐行潜变量的扰动，以及由同一矩阵决定的编辑位置。(b) 模板编码、句级规划、注意力、两层字符 LSTM 和约束解码组成共享写作网络。(c) 写作与重建混合的联合训练。(d) 通过递归变异、去重和筛选构建诗云。

**图文符号对应。** 图中的 $P,T,z_g$ 分别对应正文的原诗 $X$、模板 $C$ 和全诗潜变量 $z_0$。图 (b) 中的 $H_t,\bar{H}_\ell,u_\ell,a_t,c_t,p_t,s_{\ell-1}$ 依次对应正文的 $u_t,\bar u_\ell,r_\ell,\hat u_t,d_t,\pi_t,v_\ell$。图 (a) 的 $\epsilon$ 表示第 4.2 节限幅后的外部扰动矩阵，图 (c) 的 $\eta$ 表示训练时重参数化使用的标准正态噪声。图 (c) 的 $\mathcal{L}_{\mathrm{wCE}}$ 和 $\mathcal{L}_{\mathrm{NCE}}$ 对应第 3 节的加权字符损失 $\mathcal{L}_{\mathrm{CE}}$ 和对比损失 $\mathcal{L}_{\mathrm{con}}$。
