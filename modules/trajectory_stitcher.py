import numpy as np

class SyntheticTrajectoryStitcher:
    """
    Pairs a Duke-Gait identity with an SCface identity to simulate
    a continuous approach towards the camera across Zones 3, 2, and 1.
    """
    def __init__(self, gait_loader, face_loader, score_bank=None):
        self.gait_loader = gait_loader
        self.face_loader = face_loader
        # Optional EmpiricalScoreBank: when given, gait similarities are drawn
        # from measured BUAA-Duke-Gait PCA scores instead of fixed Gaussians.
        self.score_bank = score_bank
        
    def generate_walkup(self, enrolled_gait_id, enrolled_face_id, 
                        probe_gait_id, probe_face_id, is_evasive=False):
        """
        Yields evidence dicts simulating a walk-up.
        
        If enrolled == probe, it's a Resident.
        If enrolled_gait == probe_gait BUT enrolled_face != probe_face, 
        it's an Impersonator (tests Evidence Reversal).
        """
        
        # In a full implementation, we would extract the GEI for enrolled and probe,
        # and compute the cosine similarity. For this module, we simulate the similarity
        # score based on whether the IDs match, since PCA/GEI comparison was already
        # validated in Progress 01. We use the real GEI generation in the GaitDataLoader
        # to save to disk for manual verification.
        
        # True Gait Match check
        gait_match = (enrolled_gait_id == probe_gait_id)
        if self.score_bank is not None:
            gait_base_sim = self.score_bank.sample("gait", gait_match)
        else:
            # Extract GEI for verification (saves to disk in evaluate.py)
            probe_gei = self.gait_loader.get_tracklet_gei(probe_gait_id)
            gait_base_sim = np.random.normal(0.75, 0.05) if gait_match else np.random.normal(0.25, 0.05)
        
        # --- ZONE 3 (Far) - Distance: 4.2m (dist1) ---
        # Rely primarily on Gait. Face quality is very low.
        for i in range(15):
            sss_val = 0.4 + (i * 0.01) # SSS slowly expanding as they approach
                
            evidence = {
                "gait_similarity": np.clip(gait_base_sim + np.random.normal(0, 0.02), 0, 1),
                "fqs_value": np.random.normal(0.1, 0.05), # Face too far
                "sss_value": sss_val,
                "zone": 3,
                "candidate_resident": enrolled_gait_id,
            }
            yield evidence
            
        # --- ZONE 2 (Mid) - Distance: 2.6m (dist2) ---
        # Fusion zone. Face is viable with Super-Resolution.
        face_sim_z2 = self.face_loader.get_face_similarity(enrolled_face_id, probe_face_id, distance="dist2")
        
        for i in range(10): # Increased to 10 frames to ensure anomaly has enough time to trigger
            fqs_val = 0.1 if is_evasive else np.random.normal(0.4, 0.05)
            evidence = {
                "gait_similarity": np.clip(gait_base_sim + np.random.normal(0, 0.02), 0, 1),
                # An obfuscated face yields no usable face match
                "face_similarity": None if is_evasive else face_sim_z2,
                "fqs_value": fqs_val, # Face obfuscated if evasive
                "sss_value": 0.6,     # SSS remains high (body is close)
                "zone": 2,
                "candidate_resident": enrolled_face_id,
            }
            yield evidence
            
        # --- ZONE 1 (Close) - Distance: 1.0m (dist3) ---
        # Face is crystal clear. Highly accurate.
        face_sim_z1 = self.face_loader.get_face_similarity(enrolled_face_id, probe_face_id, distance="dist3")
        
        for i in range(10):
            fqs_val = 0.1 if is_evasive else np.random.normal(0.85, 0.05)
            evidence = {
                "gait_similarity": np.clip(gait_base_sim + np.random.normal(0, 0.02), 0, 1),
                "face_similarity": None if is_evasive else face_sim_z1,
                "fqs_value": fqs_val, # Face obfuscated if evasive
                "sss_value": 0.8,     # SSS very high
                "zone": 1,
                "candidate_resident": enrolled_face_id,
            }
            yield evidence
