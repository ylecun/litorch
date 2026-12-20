;; packages/diffusion/package.scm — Diffusion Models, Flow Matching, Score-Based & DAE Package Manifest

((name . "diffusion")
 (version . "1.0.0")
 (description . "Unified EBM-based Diffusion, Score-Based, Flow Matching, Consistency & Denoising Autoencoder library for LiTorch: VectorFieldEBM (< EBM), EnergyGradientEBM (scalar EBM <-> vector field bridge), DenoisingAutoencoder (Tweedie score), ScoreModel (NCSN/DSM + Annealed Langevin), DDPM/DDIM (eps/x0/v-pred + CFG), EDMDiffusion (Karras preconditioning + Heun), FlowMatching (Rectified Flow, OT-CFM, Trig/VP Interpolants, Reflow, Euler/Midpoint/Heun/RK4), ConsistencyModel (1-step & multistep CT), Sliced & Denoising Score Matching losses, EMAWeights, and TimeCondMLP / TimeCondUNet2d architectures.")
 (entry . "init.scm")
 (dependencies . ())
 (author . "LiTorch"))
