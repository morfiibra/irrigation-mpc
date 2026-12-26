/*
 * Scène 3D Cinéma WebGL (Three.js hors ligne) — Système d'Irrigation Multi-Zones
 * Pilote l'environnement agricole 4 parcelles, la station de pompage, les particules
 * de goutte-à-goutte/pluie/percolation, le cycle jour-nuit et le directeur de caméra.
 */
(function () {
  "use strict";

  const errorBanner = document.getElementById("error-banner");
  if (typeof THREE === "undefined") {
    errorBanner.style.display = "block";
    errorBanner.textContent =
      "Three.js introuvable (cinema_3d/vendor/three.min.js). Veuillez vérifier l'installation locale.";
    return;
  }
  const DATA = window.CINEMA_DATA;
  if (!DATA || !Array.isArray(DATA.records) || DATA.records.length === 0) {
    errorBanner.style.display = "block";
    errorBanner.textContent =
      "Données de trajectoire introuvables (cinema_3d/data/trajectory_bundle.js). Exécutez python src/cinema_exporter.py.";
    return;
  }

  // --- État de lecture & paramètres ---
  const state = {
    strategy: "C",
    cameraMode: "cinema",
    playing: true,
    speedHoursPerSec: 4.0,
    simTimeFloat: 0.0,
    nHours: DATA.records.length,
    cinemaOrbitAngle: 0.35,
  };

  // --- Initialisation Renderer & Scène ---
  const canvas = document.getElementById("cinema-canvas");
  const renderer = new THREE.WebGLRenderer({
    canvas: canvas,
    antialias: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const scene = new THREE.Scene();
  const skyColorDay = new THREE.Color(0x8ecae6);
  const skyColorSunset = new THREE.Color(0xe07a5f);
  const skyColorNight = new THREE.Color(0x0b162c);
  const skyColorRain = new THREE.Color(0x475569);
  scene.background = skyColorDay.clone();
  scene.fog = new THREE.FogExp2(0x8ecae6, 0.012);

  const camera = new THREE.PerspectiveCamera(
    46,
    window.innerWidth / window.innerHeight,
    0.1,
    180
  );
  camera.position.set(16, 13, 18);

  // --- Éclairage dynamique (Soleil + Ambiante hémisphérique + Lampe serre) ---
  const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x3b2f23, 0.65);
  scene.add(hemiLight);

  const sunLight = new THREE.DirectionalLight(0xfff5db, 1.45);
  sunLight.position.set(14, 22, 10);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.width = 1024;
  sunLight.shadow.mapSize.height = 1024;
  sunLight.shadow.camera.near = 2;
  sunLight.shadow.camera.far = 70;
  sunLight.shadow.camera.left = -18;
  sunLight.shadow.camera.right = 18;
  sunLight.shadow.camera.top = 18;
  sunLight.shadow.camera.bottom = -18;
  sunLight.shadow.bias = -0.0008;
  scene.add(sunLight);

  const sunOrb = new THREE.Mesh(
    new THREE.SphereGeometry(1.4, 20, 16),
    new THREE.MeshBasicMaterial({ color: 0xfde047 })
  );
  scene.add(sunOrb);

  const greenhouseLamp = new THREE.PointLight(0xffd166, 0.0, 9.0);
  greenhouseLamp.position.set(4.8, 2.3, 5.2);
  scene.add(greenhouseLamp);

  // --- Sol général et allées agricoles ---
  const groundMat = new THREE.MeshStandardMaterial({
    color: 0x3f4f36,
    roughness: 0.94,
    metalness: 0.02,
  });
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(90, 90), groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  const pathMat = new THREE.MeshStandardMaterial({ color: 0x9ca3af, roughness: 0.9 });
  const mainPath = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.04, 22.0), pathMat);
  mainPath.position.set(0, 0.02, 0.5);
  mainPath.receiveShadow = true;
  scene.add(mainPath);

  const crossPath = new THREE.Mesh(new THREE.BoxGeometry(16.0, 0.04, 1.8), pathMat);
  crossPath.position.set(0, 0.02, 1.7);
  crossPath.receiveShadow = true;
  scene.add(crossPath);

  // --- Construction des étiquettes flottantes françaises (CanvasTexture) ---
  function createPlotLabelSprite(text, accentHex) {
    const c = document.createElement("canvas");
    c.width = 512;
    c.height = 112;
    const ctx = c.getContext("2d");

    ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
    ctx.strokeStyle = accentHex;
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.roundRect(10, 12, 492, 88, 18);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#f8fafc";
    ctx.font = "bold 30px Segoe UI, Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, 256, 56);

    const tex = new THREE.CanvasTexture(c);
    tex.encoding = THREE.sRGBEncoding;
    const sprite = new THREE.Sprite(
      new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false })
    );
    sprite.scale.set(4.6, 1.0, 1);
    return sprite;
  }

  // --- Parcelles 1..4 : Bacs surélevés, sol dynamique et cultures procédurales ---
  const plotCoords = [
    { x: -4.8, z: -1.8, valveColor: 0xf97316, accentHex: "#f97316" },
    { x: 4.8, z: -1.8, valveColor: 0x06b6d4, accentHex: "#06b6d4" },
    { x: -4.8, z: 5.2, valveColor: 0xa855f7, accentHex: "#a855f7" },
    { x: 4.8, z: 5.2, valveColor: 0x10b981, accentHex: "#10b981" },
  ];

  const soilDryColor = new THREE.Color(0xd7b98e);
  const soilWetColor = new THREE.Color(0x4a2f18);
  const cropHealthyColor = new THREE.Color(0x2e8b57);
  const cropWheatHealthyColor = new THREE.Color(0x74a644);
  const cropStressColor = new THREE.Color(0xb8962e);

  const plotObjects = [];
  const plotW = 5.4;
  const plotD = 4.4;
  const frameMat = new THREE.MeshStandardMaterial({ color: 0x6b4f35, roughness: 0.85 });
  const pipeMetalMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.45, metalness: 0.4 });
  const trayGlassMat = new THREE.MeshStandardMaterial({
    color: 0x1e293b,
    transparent: true,
    opacity: 0.35,
    roughness: 0.2,
  });

  function buildCylinderSegment(p1, p2, radius, mat) {
    const dir = new THREE.Vector3().subVectors(p2, p1);
    const len = dir.length();
    const geom = new THREE.CylinderGeometry(radius, radius, len, 10);
    const mesh = new THREE.Mesh(geom, mat);
    mesh.position.copy(p1).add(p2).multiplyScalar(0.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
    mesh.castShadow = true;
    return mesh;
  }

  DATA.zones.forEach((zoneMeta, idx) => {
    const cfg = plotCoords[idx];
    const group = new THREE.Group();
    group.position.set(cfg.x, 0, cfg.z);
    scene.add(group);

    // Bac de drainage inférieur (visible en vue rapprochée pour la percolation)
    const drainTray = new THREE.Mesh(new THREE.BoxGeometry(plotW + 0.15, 0.16, plotD + 0.15), trayGlassMat);
    drainTray.position.y = 0.08;
    group.add(drainTray);

    // Cadre bois/pierre surélevé
    const wallThick = 0.22;
    const wallH = 0.62;
    const wallY = 0.45;
    const northW = new THREE.Mesh(new THREE.BoxGeometry(plotW + wallThick * 2, wallH, wallThick), frameMat);
    northW.position.set(0, wallY, -plotD / 2 - wallThick / 2);
    const southW = northW.clone();
    southW.position.z = plotD / 2 + wallThick / 2;
    const westW = new THREE.Mesh(new THREE.BoxGeometry(wallThick, wallH, plotD), frameMat);
    westW.position.set(-plotW / 2 - wallThick / 2, wallY, 0);
    const eastW = westW.clone();
    eastW.position.x = plotW / 2 + wallThick / 2;
    [northW, southW, westW, eastW].forEach((w) => {
      w.castShadow = true;
      w.receiveShadow = true;
      group.add(w);
    });

    // Sol dynamique (couleur & rugosité interpolées selon theta_true)
    const soilMat = new THREE.MeshStandardMaterial({
      color: soilDryColor.clone(),
      roughness: 0.9,
      metalness: 0.04,
    });
    const soilMesh = new THREE.Mesh(new THREE.BoxGeometry(plotW, 0.56, plotD), soilMat);
    soilMesh.position.y = 0.44;
    soilMesh.receiveShadow = true;
    soilMesh.castShadow = true;
    group.add(soilMesh);

    // Lignes de goutte-à-goutte posées sur le sol
    const dripMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.5 });
    const dripZOffsets = [-1.1, 0.0, 1.1];
    dripZOffsets.forEach((dz) => {
      const lineMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, plotW - 0.5, 8), dripMat);
      lineMesh.rotation.z = Math.PI / 2;
      lineMesh.position.set(0, 0.74, dz);
      group.add(lineMesh);
    });

    // Cultures distinctes par parcelle
    const cropGroup = new THREE.Group();
    cropGroup.position.y = 0.72;
    group.add(cropGroup);

    const cropMaterials = [];
    let wheatInstanced = null;
    let wheatCount = 0;

    if (idx === 0) {
      // Parcelle 1 (Sableux) : rangées de maraîchage (tomates/légumes)
      const leafMat = new THREE.MeshStandardMaterial({ color: cropHealthyColor.clone(), roughness: 0.75 });
      const fruitMat = new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.4 });
      cropMaterials.push({ mat: leafMat, baseColor: cropHealthyColor });
      for (let rz = -1.35; rz <= 1.35; rz += 0.9) {
        for (let rx = -2.0; rx <= 2.0; rx += 0.8) {
          const plant = new THREE.Group();
          plant.position.set(rx, 0, rz);
          const bush = new THREE.Mesh(new THREE.DodecahedronGeometry(0.24, 0), leafMat);
          bush.position.y = 0.26;
          bush.castShadow = true;
          plant.add(bush);
          const tomato = new THREE.Mesh(new THREE.SphereGeometry(0.06, 8, 6), fruitMat);
          tomato.position.set(0.12, 0.25, 0.12);
          plant.add(tomato);
          cropGroup.add(plant);
        }
      }
    } else if (idx === 1) {
      // Parcelle 2 (Limoneux) : verger d'arbres fruitiers
      const trunkMat = new THREE.MeshStandardMaterial({ color: 0x5c3d24, roughness: 0.9 });
      const canopyMat = new THREE.MeshStandardMaterial({ color: cropHealthyColor.clone(), roughness: 0.8 });
      cropMaterials.push({ mat: canopyMat, baseColor: cropHealthyColor });
      [-1.5, 0.0, 1.5].forEach((rx) => {
        [-1.05, 1.05].forEach((rz) => {
          const tree = new THREE.Group();
          tree.position.set(rx, 0, rz);
          const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.12, 0.75, 8), trunkMat);
          trunk.position.y = 0.37;
          trunk.castShadow = true;
          tree.add(trunk);
          const crown1 = new THREE.Mesh(new THREE.SphereGeometry(0.48, 12, 10), canopyMat);
          crown1.position.y = 0.95;
          crown1.castShadow = true;
          const crown2 = new THREE.Mesh(new THREE.SphereGeometry(0.36, 10, 8), canopyMat);
          crown2.position.set(0.16, 1.22, -0.1);
          crown2.castShadow = true;
          tree.add(crown1, crown2);
          cropGroup.add(tree);
        });
      });
    } else if (idx === 2) {
      // Parcelle 3 (Argileux) : céréales / blé dense via InstancedMesh
      const stalkMat = new THREE.MeshStandardMaterial({
        color: cropWheatHealthyColor.clone(),
        roughness: 0.75,
      });
      cropMaterials.push({ mat: stalkMat, baseColor: cropWheatHealthyColor });
      const rowsX = 16;
      const rowsZ = 10;
      wheatCount = rowsX * rowsZ;
      const stalkGeom = new THREE.CylinderGeometry(0.02, 0.035, 0.65, 6);
      stalkGeom.translate(0, 0.32, 0);
      wheatInstanced = new THREE.InstancedMesh(stalkGeom, stalkMat, wheatCount);
      wheatInstanced.castShadow = true;
      const dummy = new THREE.Object3D();
      let k = 0;
      for (let ix = 0; ix < rowsX; ix++) {
        for (let iz = 0; iz < rowsZ; iz++) {
          const px = -2.25 + (ix / (rowsX - 1)) * 4.5 + ((iz % 2) * 0.08 - 0.04);
          const pz = -1.75 + (iz / (rowsZ - 1)) * 3.5;
          dummy.position.set(px, 0, pz);
          dummy.rotation.set(0, (ix + iz) * 0.4, 0);
          dummy.scale.set(1, 0.85 + ((ix * 7 + iz * 3) % 5) * 0.06, 1);
          dummy.updateMatrix();
          wheatInstanced.setMatrixAt(k++, dummy.matrix);
        }
      }
      cropGroup.add(wheatInstanced);
    } else {
      // Parcelle 4 (Sablo-Limoneux) : serre vitrée translucide + plantes aromatiques
      const herbMat = new THREE.MeshStandardMaterial({ color: cropHealthyColor.clone(), roughness: 0.72 });
      cropMaterials.push({ mat: herbMat, baseColor: cropHealthyColor });
      for (let rz = -1.25; rz <= 1.25; rz += 0.83) {
        for (let rx = -1.85; rx <= 1.85; rx += 0.74) {
          const shrub = new THREE.Mesh(new THREE.ConeGeometry(0.22, 0.42, 7), herbMat);
          shrub.position.set(rx, 0.21, rz);
          shrub.castShadow = true;
          cropGroup.add(shrub);
        }
      }
      // Structure de la serre
      const strutMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.6, roughness: 0.35 });
      const glassMat = new THREE.MeshStandardMaterial({
        color: 0xe0f2fe,
        transparent: true,
        opacity: 0.20,
        roughness: 0.1,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const ghH = 1.65;
      [
        [-plotW / 2, -plotD / 2],
        [plotW / 2, -plotD / 2],
        [-plotW / 2, plotD / 2],
        [plotW / 2, plotD / 2],
      ].forEach(([px, pz]) => {
        const post = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, ghH, 8), strutMat);
        post.position.set(px, ghH / 2, pz);
        cropGroup.add(post);
      });
      const glassWalls = new THREE.Mesh(new THREE.BoxGeometry(plotW, ghH, plotD), glassMat);
      glassWalls.position.y = ghH / 2;
      cropGroup.add(glassWalls);

      const roof = new THREE.Mesh(new THREE.CylinderGeometry(2.6, 2.6, plotW, 4, 1, false, Math.PI / 4), glassMat);
      roof.rotation.z = Math.PI / 2;
      roof.scale.set(0.45, 1, 1.22);
      roof.position.y = ghH + 0.45;
      cropGroup.add(roof);
    }

    // Étiquette 3D flottante
    const label = createPlotLabelSprite(zoneMeta.label_fr, cfg.accentHex);
    label.position.set(0, idx === 3 ? 3.25 : 2.35, 0);
    group.add(label);

    plotObjects.push({
      zoneIndex: idx,
      meta: zoneMeta,
      group: group,
      soilMat: soilMat,
      cropGroup: cropGroup,
      cropMaterials: cropMaterials,
      worldPos: new THREE.Vector3(cfg.x, 0.8, cfg.z),
      dripZOffsets: dripZOffsets,
    });
  });

  // --- Station Hydraulique & Mécatronique ---
  const stationGroup = new THREE.Group();
  stationGroup.position.set(0, 0, -9.2);
  scene.add(stationGroup);

  const padMesh = new THREE.Mesh(
    new THREE.BoxGeometry(11.0, 0.22, 4.4),
    new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.8 })
  );
  padMesh.position.set(0, 0.11, 0.4);
  padMesh.receiveShadow = true;
  stationGroup.add(padMesh);

  // Réservoir d'eau translucide (Tank)
  const tankPos = new THREE.Vector3(-3.6, 0.22, 0.0);
  const tankRadius = 1.25;
  const tankHeight = 2.8;
  const tankShell = new THREE.Mesh(
    new THREE.CylinderGeometry(tankRadius, tankRadius, tankHeight, 24, 1, true),
    new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      transparent: true,
      opacity: 0.26,
      roughness: 0.15,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  );
  tankShell.position.set(tankPos.x, tankPos.y + tankHeight / 2, tankPos.z);
  stationGroup.add(tankShell);

  const tankCap = new THREE.Mesh(
    new THREE.CylinderGeometry(tankRadius + 0.05, tankRadius + 0.05, 0.1, 24),
    new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.5 })
  );
  tankCap.position.set(tankPos.x, tankPos.y + tankHeight + 0.05, tankPos.z);
  stationGroup.add(tankCap);

  const tankWaterGeom = new THREE.CylinderGeometry(tankRadius - 0.08, tankRadius - 0.08, tankHeight - 0.15, 24);
  tankWaterGeom.translate(0, (tankHeight - 0.15) / 2, 0);
  const tankWaterMesh = new THREE.Mesh(
    tankWaterGeom,
    new THREE.MeshStandardMaterial({
      color: 0x0ea5e9,
      transparent: true,
      opacity: 0.78,
      roughness: 0.12,
      emissive: 0x0369a1,
      emissiveIntensity: 0.22,
    })
  );
  tankWaterMesh.position.set(tankPos.x, tankPos.y + 0.04, tankPos.z);
  stationGroup.add(tankWaterMesh);

  const tankLabel = createPlotLabelSprite("Réservoir Principal", "#38bdf8");
  tankLabel.scale.set(3.8, 0.82, 1);
  tankLabel.position.set(tankPos.x, tankHeight + 1.0, tankPos.z);
  stationGroup.add(tankLabel);

  // Pompe principale avec anneau lumineux et roue tournante (impeller)
  const pumpGroup = new THREE.Group();
  pumpGroup.position.set(-0.5, 0.58, 0.0);
  stationGroup.add(pumpGroup);

  const pumpBody = new THREE.Mesh(
    new THREE.CylinderGeometry(0.44, 0.44, 0.85, 18),
    new THREE.MeshStandardMaterial({ color: 0x1d4ed8, roughness: 0.35, metalness: 0.6 })
  );
  pumpBody.rotation.z = Math.PI / 2;
  pumpBody.castShadow = true;
  pumpGroup.add(pumpBody);

  const pumpRingMat = new THREE.MeshStandardMaterial({
    color: 0x22c55e,
    emissive: 0x000000,
    emissiveIntensity: 0.0,
    roughness: 0.3,
  });
  const pumpRing = new THREE.Mesh(new THREE.TorusGeometry(0.48, 0.06, 12, 24), pumpRingMat);
  pumpRing.rotation.y = Math.PI / 2;
  pumpRing.position.x = 0.44;
  pumpGroup.add(pumpRing);

  const pumpImpeller = new THREE.Group();
  pumpImpeller.position.x = 0.48;
  const bladeMat = new THREE.MeshStandardMaterial({ color: 0xfacc15, metalness: 0.5, roughness: 0.3 });
  for (let b = 0; b < 4; b++) {
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.56, 0.12), bladeMat);
    blade.rotation.x = (b * Math.PI) / 4;
    pumpImpeller.add(blade);
  }
  pumpGroup.add(pumpImpeller);

  // Tuyau réservoir -> pompe -> collecteur
  stationGroup.add(
    buildCylinderSegment(
      new THREE.Vector3(tankPos.x + tankRadius, 0.55, 0.0),
      new THREE.Vector3(-0.95, 0.55, 0.0),
      0.09,
      pipeMetalMat
    )
  );
  stationGroup.add(
    buildCylinderSegment(
      new THREE.Vector3(0.0, 0.55, 0.0),
      new THREE.Vector3(0.0, 0.55, 1.8),
      0.09,
      pipeMetalMat
    )
  );
  stationGroup.add(
    buildCylinderSegment(
      new THREE.Vector3(-3.3, 0.55, 1.8),
      new THREE.Vector3(3.3, 0.55, 1.8),
      0.09,
      pipeMetalMat
    )
  );

  // 4 Électrovannes codées par couleur + tuyaux vers chaque parcelle
  const valveControls = [];
  const valveXPositions = [-3.0, -1.0, 1.0, 3.0];

  DATA.zones.forEach((zoneMeta, idx) => {
    const cfg = plotCoords[idx];
    const vx = valveXPositions[idx];
    const vz = 1.8;

    const vGroup = new THREE.Group();
    vGroup.position.set(vx, 0.58, vz);
    stationGroup.add(vGroup);

    const vBody = new THREE.Mesh(
      new THREE.BoxGeometry(0.36, 0.36, 0.36),
      new THREE.MeshStandardMaterial({ color: cfg.valveColor, roughness: 0.4, metalness: 0.3 })
    );
    vBody.castShadow = true;
    vGroup.add(vBody);

    const vGlowMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      emissive: 0x000000,
      emissiveIntensity: 0.0,
      roughness: 0.3,
    });
    const vCap = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.16, 12), vGlowMat);
    vCap.position.y = 0.24;
    vGroup.add(vCap);

    const vLever = new THREE.Mesh(
      new THREE.BoxGeometry(0.38, 0.05, 0.08),
      new THREE.MeshStandardMaterial({ color: 0xf8fafc })
    );
    vLever.position.y = 0.35;
    vGroup.add(vLever);

    // Tuyau actif coloré de la vanne jusqu'au bac de la parcelle
    const feedMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      emissive: 0x000000,
      roughness: 0.4,
      metalness: 0.35,
    });
    const pStart = new THREE.Vector3(vx, 0.45, -9.2 + vz + 0.18);
    const pMid = new THREE.Vector3(cfg.x, 0.45, -5.8);
    const pEnd = new THREE.Vector3(cfg.x, 0.72, cfg.z - plotD / 2);

    scene.add(buildCylinderSegment(pStart, pMid, 0.06, feedMat));
    scene.add(buildCylinderSegment(pMid, pEnd, 0.06, feedMat));

    valveControls.push({ vGlowMat, vLever, feedMat });
  });

  // --- Particules d'irrigation goutte-à-goutte (InstancedMesh) ---
  const DRIP_COUNT = 120;
  const dripGeom = new THREE.SphereGeometry(0.045, 6, 6);
  const dripParticleMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.88,
  });
  const dripInstanced = new THREE.InstancedMesh(dripGeom, dripParticleMat, DRIP_COUNT);
  dripInstanced.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  dripInstanced.visible = false;
  scene.add(dripInstanced);

  const dripSeeds = [];
  for (let i = 0; i < DRIP_COUNT; i++) {
    dripSeeds.push({
      phase: Math.random(),
      lineIdx: i % 3,
      xFrac: ((i / 3) % 40) / 39,
    });
  }

  // --- Particules de percolation (drainage sous le bac si drainage_mm > 0) ---
  const PERC_COUNT = 48;
  const percGeom = new THREE.SphereGeometry(0.05, 6, 6);
  const percMat = new THREE.MeshBasicMaterial({
    color: 0x0284c7,
    transparent: true,
    opacity: 0.75,
  });
  const percInstanced = new THREE.InstancedMesh(percGeom, percMat, PERC_COUNT);
  percInstanced.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  percInstanced.visible = false;
  scene.add(percInstanced);

  // --- Système de pluie 3D ---
  const RAIN_COUNT = 650;
  const rainPositions = new Float32Array(RAIN_COUNT * 3);
  for (let i = 0; i < RAIN_COUNT; i++) {
    rainPositions[i * 3] = (Math.random() - 0.5) * 30;
    rainPositions[i * 3 + 1] = Math.random() * 14;
    rainPositions[i * 3 + 2] = (Math.random() - 0.5) * 30;
  }
  const rainGeom = new THREE.BufferGeometry();
  rainGeom.setAttribute("position", new THREE.BufferAttribute(rainPositions, 3));
  const rainMat = new THREE.PointsMaterial({
    color: 0xbae6fd,
    size: 0.14,
    transparent: true,
    opacity: 0.72,
  });
  const rainPoints = new THREE.Points(rainGeom, rainMat);
  rainPoints.visible = false;
  scene.add(rainPoints);

  // --- Directeur de caméra et contrôle souris libre ---
  const camTargetCurrent = new THREE.Vector3(0, 1.0, 1.0);
  const camTargetDesired = new THREE.Vector3(0, 1.0, 1.0);
  const camPosDesired = new THREE.Vector3(16, 13, 18);

  const freeSpherical = { theta: 0.72, phi: 0.92, radius: 22.0 };
  const freeTarget = new THREE.Vector3(0, 1.0, 0.5);
  let isDragging = false;
  let isPanning = false;
  let lastMouse = { x: 0, y: 0 };

  canvas.addEventListener("pointerdown", (e) => {
    isDragging = true;
    isPanning = e.button === 2 || e.shiftKey;
    lastMouse = { x: e.clientX, y: e.clientY };
    if (state.cameraMode !== "free") {
      state.cameraMode = "free";
      document.getElementById("camera-mode-select").value = "free";
      const offset = new THREE.Vector3().subVectors(camera.position, camTargetCurrent);
      freeSpherical.radius = Math.max(5.5, Math.min(48, offset.length()));
      freeSpherical.phi = Math.max(0.25, Math.min(1.42, Math.acos(offset.y / freeSpherical.radius)));
      freeSpherical.theta = Math.atan2(offset.x, offset.z);
      freeTarget.copy(camTargetCurrent);
    }
  });
  window.addEventListener("pointerup", () => {
    isDragging = false;
    isPanning = false;
  });
  window.addEventListener("pointermove", (e) => {
    if (!isDragging) return;
    const dx = e.clientX - lastMouse.x;
    const dy = e.clientY - lastMouse.y;
    lastMouse = { x: e.clientX, y: e.clientY };
    if (isPanning) {
      freeTarget.x -= dx * 0.025;
      freeTarget.z -= dy * 0.025;
    } else {
      freeSpherical.theta -= dx * 0.007;
      freeSpherical.phi = Math.max(0.22, Math.min(1.42, freeSpherical.phi - dy * 0.006));
    }
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      if (state.cameraMode !== "free") {
        state.cameraMode = "free";
        document.getElementById("camera-mode-select").value = "free";
        freeTarget.copy(camTargetCurrent);
      }
      freeSpherical.radius = Math.max(5.5, Math.min(48, freeSpherical.radius + e.deltaY * 0.015));
    },
    { passive: false }
  );
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  // --- Construction initiale des barres d'humidité HUD ---
  const barsContainer = document.getElementById("zone-bars-container");
  const zoneBarRefs = [];
  DATA.zones.forEach((z, idx) => {
    const div = document.createElement("div");
    div.className = "zone-bar-item";
    const spanFull = Math.max(0.01, z.theta_cc * 1.15 - z.theta_pfp);
    const stressPct = Math.min(95, Math.max(5, ((z.theta_stress - z.theta_pfp) / spanFull) * 100));
    const ccPct = Math.min(96, Math.max(10, ((z.theta_cc - z.theta_pfp) / spanFull) * 100));

    div.innerHTML = `
      <div class="zone-bar-head">
        <span>${z.label_fr}</span>
        <span id="z-val-${idx}">--</span>
      </div>
      <div class="zone-track">
        <div id="z-fill-${idx}" class="zone-fill"></div>
        <div class="zone-marker" style="left:${stressPct.toFixed(1)}%;" title="Seuil stress"></div>
        <div class="zone-marker" style="left:${ccPct.toFixed(1)}%;" title="Capacité au champ"></div>
      </div>
      <div class="zone-sub">
        <span>PFP ${z.theta_pfp.toFixed(2)}</span>
        <span>Stress ${z.theta_stress.toFixed(2)} | CC ${z.theta_cc.toFixed(2)}</span>
      </div>
    `;
    barsContainer.appendChild(div);
    zoneBarRefs.push({
      valEl: document.getElementById(`z-val-${idx}`),
      fillEl: document.getElementById(`z-fill-${idx}`),
      spanFull: spanFull,
      pfp: z.theta_pfp,
      stress: z.theta_stress,
      cc: z.theta_cc,
    });
  });

  // --- Écouteurs d'interface HUD ---
  document.querySelectorAll("button[data-strat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.strategy = btn.getAttribute("data-strat");
      document.querySelectorAll("button[data-strat]").forEach((b) => {
        b.classList.remove("active", "active-c");
      });
      btn.classList.add(state.strategy === "C" ? "active-c" : "active");
    });
  });

  document.getElementById("camera-mode-select").addEventListener("change", (e) => {
    state.cameraMode = e.target.value;
  });

  const playPauseBtn = document.getElementById("btn-play-pause");
  playPauseBtn.addEventListener("click", () => {
    state.playing = !state.playing;
    playPauseBtn.textContent = state.playing ? "⏸ Pause" : "▶ Lecture";
    playPauseBtn.classList.toggle("active", state.playing);
  });

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.speedHoursPerSec = parseFloat(btn.getAttribute("data-speed"));
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  const scrubber = document.getElementById("time-scrubber");
  scrubber.max = String(state.nHours - 1);
  scrubber.addEventListener("input", (e) => {
    state.simTimeFloat = parseFloat(e.target.value);
  });

  // --- Objets réutilisables pour la boucle 60 FPS ---
  const dummyObj = new THREE.Object3D();
  const tempSkyColor = new THREE.Color();
  const tempSoilColor = new THREE.Color();
  const tempCropColor = new THREE.Color();
  let lastClockMs = performance.now();

  function updateWeatherAndSun(hourFloat, rainMm) {
    // Angle solaire sur 24h : lever 6h, zénith 12.5h, coucher 19h
    const dayAngle = ((hourFloat - 6.0) / 13.0) * Math.PI;
    const isDay = hourFloat >= 6.0 && hourFloat <= 19.0;
    const sunElev = isDay ? Math.sin(dayAngle) : -0.35;
    const sunX = isDay ? -Math.cos(dayAngle) * 26.0 : -15.0;
    const sunY = Math.max(2.5, sunElev * 24.0);
    const sunZ = 8.0;

    sunLight.position.set(sunX, sunY, sunZ);
    sunOrb.position.set(sunX * 1.4, sunElev * 30.0, sunZ * 1.4);
    sunOrb.visible = sunElev > -0.05;

    if (!isDay) {
      tempSkyColor.copy(skyColorNight);
      sunLight.intensity = 0.25;
      sunLight.color.setHex(0x60a5fa);
      hemiLight.intensity = 0.35;
      greenhouseLamp.intensity = 1.6;
    } else if (sunElev < 0.32) {
      const k = Math.max(0, sunElev / 0.32);
      tempSkyColor.copy(skyColorSunset).lerp(skyColorDay, k);
      sunLight.intensity = 0.65 + k * 0.75;
      sunLight.color.setHex(0xffb77a).lerp(new THREE.Color(0xfff5db), k);
      hemiLight.intensity = 0.48 + k * 0.2;
      greenhouseLamp.intensity = (1.0 - k) * 0.8;
    } else {
      tempSkyColor.copy(skyColorDay);
      sunLight.intensity = 1.45;
      sunLight.color.setHex(0xfff5db);
      hemiLight.intensity = 0.72;
      greenhouseLamp.intensity = 0.0;
    }

    if (rainMm > 0.01) {
      tempSkyColor.lerp(skyColorRain, Math.min(0.75, 0.35 + rainMm * 0.1));
      sunLight.intensity *= 0.65;
    }
    scene.background.copy(tempSkyColor);
    scene.fog.color.copy(tempSkyColor);
  }

  function animate(nowMs) {
    requestAnimationFrame(animate);
    const dt = Math.max(0, Math.min(0.05, (nowMs - lastClockMs) / 1000.0));
    lastClockMs = nowMs;

    if (state.playing) {
      state.simTimeFloat += dt * state.speedHoursPerSec;
      if (state.simTimeFloat >= state.nHours - 1) {
        state.simTimeFloat = 0.0;
      }
      scrubber.value = String(Math.floor(state.simTimeFloat));
    }

    const idx0 = Math.min(state.nHours - 1, Math.max(0, Math.floor(state.simTimeFloat)));
    const idx1 = Math.min(state.nHours - 1, idx0 + 1);
    const frac = state.simTimeFloat - idx0;

    const rec0 = DATA.records[idx0];
    const rec1 = DATA.records[idx1];
    const strat0 = rec0[state.strategy];
    const strat1 = rec1[state.strategy];
    const refA0 = rec0["A"];
    const refA1 = rec1["A"];

    const action = strat0.action;
    const rainMm = rec0.P_eff_true;
    const hourSmooth = rec0.hour + frac;

    // 1) Cycle Soleil / Jour-Nuit / Pluie
    updateWeatherAndSun(hourSmooth, rainMm);
    if (rainMm > 0.01) {
      rainPoints.visible = true;
      const posAttr = rainGeom.getAttribute("position");
      const arr = posAttr.array;
      const fallSpeed = 18.0 + Math.min(10.0, rainMm * 2.0);
      for (let i = 0; i < RAIN_COUNT; i++) {
        arr[i * 3 + 1] -= fallSpeed * dt;
        if (arr[i * 3 + 1] < 0) {
          arr[i * 3 + 1] = 14.0;
        }
      }
      posAttr.needsUpdate = true;
    } else {
      rainPoints.visible = false;
    }

    // 2) Réservoir, Pompe & Vannes
    const cumWater = strat0.cumulative_water_m3 + frac * (strat1.cumulative_water_m3 - strat0.cumulative_water_m3);
    const tankCap = DATA.meta.tank_capacity_m3 || 30.0;
    const tankFill = Math.max(0.06, Math.min(1.0, 1.0 - cumWater / tankCap));
    tankWaterMesh.scale.y = tankFill;

    if (action > 0) {
      pumpImpeller.rotation.x += dt * 14.0;
      pumpRingMat.emissive.setHex(0x22c55e);
      pumpRingMat.emissiveIntensity = 0.85 + 0.25 * Math.sin(nowMs * 0.01);
    } else {
      pumpRingMat.emissive.setHex(0x000000);
      pumpRingMat.emissiveIntensity = 0.0;
    }

    valveControls.forEach((vc, idx) => {
      const isActive = action === idx + 1;
      vc.vLever.rotation.y = isActive ? Math.PI / 2 : 0.0;
      vc.vGlowMat.color.setHex(isActive ? 0x22c55e : 0x334155);
      vc.vGlowMat.emissive.setHex(isActive ? 0x16a34a : 0x000000);
      vc.vGlowMat.emissiveIntensity = isActive ? 0.9 : 0.0;
      vc.feedMat.color.setHex(isActive ? 0x38bdf8 : 0x334155);
      vc.feedMat.emissive.setHex(isActive ? 0x0284c7 : 0x000000);
      vc.feedMat.emissiveIntensity = isActive ? 0.45 : 0.0;
    });

    // 3) Humidité du sol, santé des cultures & particules goutte-à-goutte / percolation
    let anyDrainage = false;
    let percSlot = 0;

    plotObjects.forEach((po, idx) => {
      const th0 = strat0.theta_true[idx];
      const th1 = strat1.theta_true[idx];
      const th = th0 + frac * (th1 - th0);
      const pfp = po.meta.theta_pfp;
      const stress = po.meta.theta_stress;
      const cc = po.meta.theta_cc;

      const wetness = Math.max(0.0, Math.min(1.05, (th - pfp) / Math.max(1e-5, cc - pfp)));
      tempSoilColor.copy(soilDryColor).lerp(soilWetColor, Math.min(1.0, wetness));
      po.soilMat.color.copy(tempSoilColor);
      po.soilMat.roughness = 0.95 - Math.min(1.0, wetness) * 0.56;

      // Réponse physiologique des plantes en cas de stress hydrique
      const stressRatio = th < stress ? Math.min(1.0, (stress - th) / Math.max(1e-5, stress - pfp)) : 0.0;
      po.cropGroup.scale.y = 1.0 - stressRatio * 0.22;
      po.cropGroup.rotation.z = stressRatio * 0.08 * Math.sin(nowMs * 0.002 + idx);
      if (idx === 2) {
        // Légère brise sur le blé
        po.cropGroup.rotation.x = 0.025 * Math.sin(nowMs * 0.0018);
      }
      po.cropMaterials.forEach((cm) => {
        tempCropColor.copy(cm.baseColor).lerp(cropStressColor, stressRatio * 0.85);
        cm.mat.color.copy(tempCropColor);
      });

      // Barres HUD
      const br = zoneBarRefs[idx];
      const barPct = Math.max(2, Math.min(100, ((th - br.pfp) / br.spanFull) * 100));
      br.fillEl.style.width = `${barPct.toFixed(1)}%`;
      if (th < br.stress) {
        br.fillEl.style.backgroundColor = "#f59e0b";
      } else if (th > br.cc) {
        br.fillEl.style.backgroundColor = "#38bdf8";
      } else {
        br.fillEl.style.backgroundColor = "#22c55e";
      }
      br.valEl.textContent = `${th.toFixed(3)} m³/m³`;

      // Percolation sous la parcelle si drainage_mm > 0
      const drainMm = strat0.drainage_mm ? strat0.drainage_mm[idx] : th > cc ? 1.0 : 0.0;
      if (drainMm > 0.001) {
        anyDrainage = true;
        for (let p = 0; p < 12; p++) {
          const dropIdx = percSlot++;
          if (dropIdx >= PERC_COUNT) break;
          const phase = ((nowMs * 0.0015 + p * 0.17 + idx * 0.3) % 1.0);
          dummyObj.position.set(
            po.group.position.x + ((p % 4) - 1.5) * 1.1,
            0.22 - phase * 0.2,
            po.group.position.z + (Math.floor(p / 4) - 1) * 1.1
          );
          dummyObj.scale.setScalar(1.0);
          dummyObj.updateMatrix();
          percInstanced.setMatrixAt(dropIdx, dummyObj.matrix);
        }
      }
    });

    percInstanced.visible = anyDrainage;
    if (anyDrainage) {
      for (let k = percSlot; k < PERC_COUNT; k++) {
        dummyObj.position.set(0, -10, 0);
        dummyObj.scale.setScalar(0.001);
        dummyObj.updateMatrix();
        percInstanced.setMatrixAt(k, dummyObj.matrix);
      }
      percInstanced.instanceMatrix.needsUpdate = true;
    }

    // Particules goutte-à-goutte sur la parcelle active
    if (action > 0) {
      const targetPlot = plotObjects[action - 1];
      dripInstanced.visible = true;
      for (let i = 0; i < DRIP_COUNT; i++) {
        const ds = dripSeeds[i];
        const phase = (ds.phase + nowMs * 0.0022) % 1.0;
        const px = targetPlot.group.position.x - 2.35 + ds.xFrac * 4.7;
        const pz = targetPlot.group.position.z + targetPlot.dripZOffsets[ds.lineIdx];
        const py = 0.78 - phase * 0.24;
        dummyObj.position.set(px, py, pz);
        dummyObj.scale.setScalar(1.0 - phase * 0.45);
        dummyObj.updateMatrix();
        dripInstanced.setMatrixAt(i, dummyObj.matrix);
      }
      dripInstanced.instanceMatrix.needsUpdate = true;
    } else {
      dripInstanced.visible = false;
    }

    // 4) Directeur de Caméra (5 modes)
    if (state.cameraMode === "cinema") {
      state.cinemaOrbitAngle += dt * 0.14;
      const focusIdx = action > 0 ? action - 1 : Math.floor(idx0 / 12) % plotObjects.length;
      const focusPlot = plotObjects[focusIdx];
      camTargetDesired.set(focusPlot.group.position.x * 0.35, 1.1, focusPlot.group.position.z * 0.35);
      camPosDesired.set(
        Math.cos(state.cinemaOrbitAngle) * 16.5,
        9.2 + Math.sin(state.cinemaOrbitAngle * 0.7) * 2.2,
        Math.sin(state.cinemaOrbitAngle) * 16.5
      );
    } else if (state.cameraMode === "drone") {
      camTargetDesired.set(0, 0.8, -0.5);
      camPosDesired.set(0.0, 19.5, 20.5);
    } else if (state.cameraMode === "station") {
      camTargetDesired.set(-0.6, 1.1, -8.2);
      camPosDesired.set(4.5, 4.6, -2.5);
    } else if (state.cameraMode === "active_plot") {
      let targetIdx = action > 0 ? action - 1 : 0;
      if (action === 0) {
        // Si repos, suit la parcelle la plus sèche relativement à son seuil de stress
        let worstDef = -999;
        plotObjects.forEach((po, idx) => {
          const d = (po.meta.theta_stress - strat0.theta_true[idx]) / (po.meta.theta_stress - po.meta.theta_pfp);
          if (d > worstDef) {
            worstDef = d;
            targetIdx = idx;
          }
        });
      }
      const tp = plotObjects[targetIdx];
      camTargetDesired.set(tp.group.position.x, 1.0, tp.group.position.z);
      camPosDesired.set(tp.group.position.x + 5.8, 4.8, tp.group.position.z + 6.2);
    } else if (state.cameraMode === "free") {
      camTargetDesired.copy(freeTarget);
      camPosDesired.set(
        freeTarget.x + freeSpherical.radius * Math.sin(freeSpherical.phi) * Math.sin(freeSpherical.theta),
        freeTarget.y + freeSpherical.radius * Math.cos(freeSpherical.phi),
        freeTarget.z + freeSpherical.radius * Math.sin(freeSpherical.phi) * Math.cos(freeSpherical.theta)
      );
    }

    const damp = 1.0 - Math.exp(-3.8 * dt);
    camera.position.lerp(camPosDesired, damp);
    camTargetCurrent.lerp(camTargetDesired, damp);
    camera.lookAt(camTargetCurrent);

    // 5) Mise à jour du HUD numérique français
    const dayNum = Math.floor(idx0 / 24) + 1;
    const hrStr = String(rec0.hour).padStart(2, "0") + ":00";
    document.getElementById("pill-time").textContent = `Jour ${dayNum} · ${hrStr} (t = ${idx0} h)`;

    const weatherPill = document.getElementById("pill-weather");
    if (rainMm > 0.01) {
      weatherPill.textContent = `Pluie ${rainMm.toFixed(1)} mm/h · ET₀ ${rec0.ET0_true.toFixed(2)}`;
    } else if (rec0.hour < 6 || rec0.hour > 19) {
      weatherPill.textContent = `Nuit claire · ET₀ ${rec0.ET0_true.toFixed(2)} mm/h`;
    } else {
      weatherPill.textContent = `Ensoleillé · ET₀ ${rec0.ET0_true.toFixed(2)} mm/h`;
    }

    const valvePill = document.getElementById("pill-valve");
    if (action > 0) {
      valvePill.textContent = `Pompe ACTIVE · Vanne ${action} ouverte`;
      valvePill.className = "pill pill-valve-active";
    } else {
      valvePill.textContent = "Pompe : Veille (0)";
      valvePill.className = "pill pill-valve-idle";
    }

    document.getElementById("scrub-label").textContent = `t = ${idx0} / ${state.nHours - 1} h`;
    document.getElementById("tank-label").textContent = `Réservoir : ${(tankFill * 100).toFixed(0)} %`;
    document.getElementById("kpi-temp").textContent = `${rec0.T_air.toFixed(1)} °C`;
    document.getElementById("kpi-rh").textContent = `${rec0.RH_air.toFixed(1)} %`;
    document.getElementById("kpi-water").textContent = `${cumWater.toFixed(2)} m³`;
    document.getElementById("kpi-stress").textContent = `${strat0.cumulative_stress.toFixed(3)}`;
    document.getElementById("kpi-drain").textContent = `${strat0.cumulative_drainage_m3.toFixed(2)} m³`;

    const waterA = refA0.cumulative_water_m3 + frac * (refA1.cumulative_water_m3 - refA0.cumulative_water_m3);
    const savingEl = document.getElementById("kpi-saving");
    if (state.strategy === "A" || waterA <= 1e-6) {
      savingEl.textContent = "Référence";
      savingEl.className = "kpi-val";
    } else {
      const pct = ((waterA - cumWater) / waterA) * 100.0;
      savingEl.textContent = `${pct >= 0 ? "+" : ""}${pct.toFixed(1)} %`;
      savingEl.className = `kpi-val ${pct >= 0 ? "saving-pos" : "saving-neg"}`;
    }

    renderer.render(scene, camera);
  }

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  requestAnimationFrame(animate);
})();
