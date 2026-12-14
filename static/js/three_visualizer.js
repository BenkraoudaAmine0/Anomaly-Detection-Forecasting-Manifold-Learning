/**
 * Three.js 3D Interactive Visualization Module
 * - 3D Feature Space Anomaly Point Cloud with OrbitControls and Model Switching
 * - 3D Phase-Space Trajectory (yt-2, yt-1, yt) for Forecasting
 */

class AnomalyVisualizer3D {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = null;
        this.pointsData = [];
        this.currentModel = 'consensus';
        this.inlierMesh = null;
        this.outlierMesh = null;
        this.haloGroup = null;
        this.raycaster = new THREE.Raycaster();
        this.mouse = new THREE.Vector2();
        this.tooltip = null;
        this.animId = null;
        this.initTooltip();
    }

    initTooltip() {
        this.tooltip = document.createElement('div');
        this.tooltip.style.position = 'absolute';
        this.tooltip.style.display = 'none';
        this.tooltip.style.padding = '8px 12px';
        this.tooltip.style.background = 'rgba(15, 23, 42, 0.9)';
        this.tooltip.style.color = '#F8FAFC';
        this.tooltip.style.border = '1px solid rgba(255, 255, 255, 0.2)';
        this.tooltip.style.borderRadius = '8px';
        this.tooltip.style.fontSize = '12px';
        this.tooltip.style.pointerEvents = 'none';
        this.tooltip.style.zIndex = '50';
        this.tooltip.style.fontFamily = 'monospace';
        this.container.appendChild(this.tooltip);
    }

    init(pointsData) {
        this.pointsData = pointsData || [];
        if (!this.container) return;

        // Cleanup any prior renderer
        if (this.animId) cancelAnimationFrame(this.animId);
        this.container.innerHTML = '';
        this.container.appendChild(this.tooltip);

        const width = this.container.clientWidth;
        const height = this.container.clientHeight;

        // Scene
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x0a0d14);

        // Camera
        this.camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
        this.camera.position.set(24, 20, 28);

        // Renderer
        this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        this.renderer.setSize(width, height);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.container.appendChild(this.renderer.domElement);

        // Controls
        if (typeof THREE.OrbitControls !== 'undefined') {
            this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
            this.controls.enableDamping = true;
            this.controls.dampingFactor = 0.05;
        }

        // Lighting
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.8);
        this.scene.add(ambientLight);
        const dirLight = new THREE.DirectionalLight(0xffffff, 1.2);
        dirLight.position.set(20, 40, 20);
        this.scene.add(dirLight);

        // Reference Grid & Axes
        const gridHelper = new THREE.GridHelper(30, 15, 0x334155, 0x1e293b);
        gridHelper.position.y = -15;
        this.scene.add(gridHelper);

        const boxGeo = new THREE.BoxGeometry(30, 30, 30);
        const boxWire = new THREE.WireframeGeometry(boxGeo);
        const boxLine = new THREE.LineSegments(boxWire, new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.35 }));
        this.scene.add(boxLine);

        // Build Point Meshes
        this.renderPoints();

        // Mouse Listeners
        this.renderer.domElement.addEventListener('mousemove', (e) => this.onMouseMove(e));
        window.addEventListener('resize', () => this.onResize());

        this.animate();
    }

    renderPoints() {
        if (!this.pointsData || this.pointsData.length === 0) return;

        // Remove old objects
        if (this.inlierMesh) this.scene.remove(this.inlierMesh);
        if (this.outlierMesh) this.scene.remove(this.outlierMesh);
        if (this.haloGroup) this.scene.remove(this.haloGroup);

        const inliers = [];
        const outliers = [];

        this.pointsData.forEach(p => {
            const isOutlier = (p.flags[this.currentModel] === 1);
            if (isOutlier) {
                outliers.push(p);
            } else {
                inliers.push(p);
            }
        });

        // 1. Inliers InstancedMesh
        if (inliers.length > 0) {
            const inlierGeo = new THREE.SphereGeometry(0.24, 8, 8);
            const inlierMat = new THREE.MeshStandardMaterial({
                color: 0x22d3ee,
                roughness: 0.3,
                metalness: 0.2,
                transparent: true,
                opacity: 0.75
            });
            this.inlierMesh = new THREE.InstancedMesh(inlierGeo, inlierMat, inliers.length);
            const dummy = new THREE.Object3D();
            inliers.forEach((p, idx) => {
                dummy.position.set(p.x, p.y, p.z);
                dummy.scale.set(1, 1, 1);
                dummy.updateMatrix();
                this.inlierMesh.setMatrixAt(idx, dummy.matrix);
            });
            this.inlierMesh.instanceMatrix.needsUpdate = true;
            this.scene.add(this.inlierMesh);
        }

        // 2. Outliers (Glowing Pink Spheres & Halos)
        if (outliers.length > 0) {
            const outlierGeo = new THREE.SphereGeometry(0.55, 12, 12);
            const outlierMat = new THREE.MeshStandardMaterial({
                color: 0xf43f5e,
                emissive: 0xe11d48,
                emissiveIntensity: 0.8,
                roughness: 0.2
            });
            this.outlierMesh = new THREE.InstancedMesh(outlierGeo, outlierMat, outliers.length);
            const dummy = new THREE.Object3D();

            this.haloGroup = new THREE.Group();
            const ringGeo = new THREE.RingGeometry(0.7, 0.9, 16);
            const ringMat = new THREE.MeshBasicMaterial({ color: 0xfb7185, side: THREE.DoubleSide, transparent: true, opacity: 0.6 });

            outliers.forEach((p, idx) => {
                dummy.position.set(p.x, p.y, p.z);
                dummy.scale.set(1, 1, 1);
                dummy.updateMatrix();
                this.outlierMesh.setMatrixAt(idx, dummy.matrix);

                const ring = new THREE.Mesh(ringGeo, ringMat);
                ring.position.set(p.x, p.y, p.z);
                ring.lookAt(this.camera.position);
                this.haloGroup.add(ring);
            });
            this.outlierMesh.instanceMatrix.needsUpdate = true;
            this.scene.add(this.outlierMesh);
            this.scene.add(this.haloGroup);
        }
    }

    switchModel(modelKey) {
        this.currentModel = modelKey;
        this.renderPoints();
    }

    onMouseMove(event) {
        const rect = this.renderer.domElement.getBoundingClientRect();
        this.mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        this.mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        this.raycaster.setFromCamera(this.mouse, this.camera);
        let hoveredPoint = null;
        let minDist = 1.0;

        // Find closest point to ray
        for (let i = 0; i < this.pointsData.length; i += 2) {
            const p = this.pointsData[i];
            const ptVec = new THREE.Vector3(p.x, p.y, p.z);
            const dist = this.raycaster.ray.distanceToPoint(ptVec);
            if (dist < minDist) {
                minDist = dist;
                hoveredPoint = p;
            }
        }

        if (hoveredPoint) {
            this.tooltip.style.display = 'block';
            this.tooltip.style.left = `${event.clientX - rect.left + 15}px`;
            this.tooltip.style.top = `${event.clientY - rect.top + 10}px`;
            const score = hoveredPoint.scores[this.currentModel];
            const flag = hoveredPoint.flags[this.currentModel] === 1 ? '<span style="color:#f43f5e;font-weight:bold;">OUTLIER</span>' : '<span style="color:#22d3ee;">NORMAL</span>';
            this.tooltip.innerHTML = `
                <div><strong>Sample #${hoveredPoint.idx}</strong></div>
                <div>Status: ${flag}</div>
                <div>Anomaly Score: <strong>${score}</strong></div>
                <div style="color:#94a3b8;font-size:10px;">(x:${hoveredPoint.x}, y:${hoveredPoint.y}, z:${hoveredPoint.z})</div>
            `;
        } else {
            this.tooltip.style.display = 'none';
        }
    }

    onResize() {
        if (!this.container || !this.renderer) return;
        const width = this.container.clientWidth;
        const height = this.container.clientHeight;
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(width, height);
    }

    animate() {
        this.animId = requestAnimationFrame(() => this.animate());
        if (this.controls) this.controls.update();

        // Orient outlier rings towards camera
        if (this.haloGroup && this.camera) {
            this.haloGroup.children.forEach(ring => {
                ring.lookAt(this.camera.position);
            });
        }

        this.renderer.render(this.scene, this.camera);
    }
}

class PhaseSpaceVisualizer3D {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = null;
        this.animId = null;
    }

    init(trajectoryData) {
        if (!this.container || !trajectoryData || trajectoryData.length === 0) return;
        if (this.animId) cancelAnimationFrame(this.animId);
        this.container.innerHTML = '';

        const width = this.container.clientWidth;
        const height = this.container.clientHeight;

        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x080b12);

        this.camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
        this.camera.position.set(30, 25, 30);

        this.renderer = new THREE.WebGLRenderer({ antialias: true });
        this.renderer.setSize(width, height);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.container.appendChild(this.renderer.domElement);

        if (typeof THREE.OrbitControls !== 'undefined') {
            this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
            this.controls.enableDamping = true;
            this.controls.autoRotate = true;
            this.controls.autoRotateSpeed = 1.0;
        }

        // Lighting
        this.scene.add(new THREE.AmbientLight(0xffffff, 0.7));
        const dirLight = new THREE.DirectionalLight(0xffffff, 1.0);
        dirLight.position.set(20, 30, 20);
        this.scene.add(dirLight);

        // Normalize coordinates to [-12, 12] box
        const xs = trajectoryData.map(p => p.x);
        const ys = trajectoryData.map(p => p.y);
        const zs = trajectoryData.map(p => p.z);
        const minX = Math.min(...xs), maxX = Math.max(...xs);
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        const minZ = Math.min(...zs), maxZ = Math.max(...zs);

        const rangeX = (maxX - minX) || 1;
        const rangeY = (maxY - minY) || 1;
        const rangeZ = (maxZ - minZ) || 1;

        const points = trajectoryData.map(p => {
            const x = ((p.x - minX) / rangeX - 0.5) * 24;
            const y = ((p.y - minY) / rangeY - 0.5) * 24;
            const z = ((p.z - minZ) / rangeZ - 0.5) * 24;
            return new THREE.Vector3(x, y, z);
        });

        // 3D Spline Curve Trajectory
        const curve = new THREE.CatmullRomCurve3(points);
        const tubeGeo = new THREE.TubeGeometry(curve, 200, 0.15, 8, false);

        // Gradient or glowing neon material
        const tubeMat = new THREE.MeshStandardMaterial({
            color: 0x6366f1,
            emissive: 0x4f46e5,
            emissiveIntensity: 0.4,
            roughness: 0.3
        });
        const tubeMesh = new THREE.Mesh(tubeGeo, tubeMat);
        this.scene.add(tubeMesh);

        // Grid
        const grid = new THREE.GridHelper(30, 15, 0x334155, 0x1e293b);
        grid.position.y = -13;
        this.scene.add(grid);

        window.addEventListener('resize', () => this.onResize());

        this.animate();
    }

    onResize() {
        if (!this.container || !this.renderer || !this.camera) return;
        const w = this.container.clientWidth;
        const h = this.container.clientHeight;
        if (w <= 0 || h <= 0) return;
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h);
    }

    animate() {
        this.animId = requestAnimationFrame(() => this.animate());
        if (this.controls) this.controls.update();
        this.renderer.render(this.scene, this.camera);
    }
}

class ManifoldVisualizer3D {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = null;
        this.embeddingsByModel = {};
        this.currentModel = 'tsne';
        this.pointMeshes = [];
        this.raycaster = new THREE.Raycaster();
        this.mouse = new THREE.Vector2();
        this.tooltip = null;
        this.animId = null;
        this.palette = [0x10B981, 0x38BDF8, 0xF59E0B, 0xF43F5E, 0x8B5CF6, 0xEC4899];
        this.initTooltip();
    }

    initTooltip() {
        if (!this.container) return;
        this.tooltip = document.createElement('div');
        this.tooltip.style.position = 'absolute';
        this.tooltip.style.display = 'none';
        this.tooltip.style.padding = '8px 12px';
        this.tooltip.style.background = 'rgba(15, 23, 42, 0.92)';
        this.tooltip.style.color = '#F8FAFC';
        this.tooltip.style.border = '1px solid rgba(255, 255, 255, 0.2)';
        this.tooltip.style.borderRadius = '8px';
        this.tooltip.style.fontSize = '12px';
        this.tooltip.style.pointerEvents = 'none';
        this.tooltip.style.zIndex = '50';
        this.tooltip.style.fontFamily = 'monospace';
        this.container.appendChild(this.tooltip);
    }

    init(embeddingsByModel, defaultModel = 'tsne') {
        this.embeddingsByModel = embeddingsByModel || {};
        this.currentModel = defaultModel;
        if (!this.container) return;

        if (this.animId) cancelAnimationFrame(this.animId);
        // Preserve overlay controls and info badge inside container
        const overlays = Array.from(this.container.querySelectorAll('.three-overlay-controls, .three-info-badge'));
        this.container.innerHTML = '';
        overlays.forEach(el => this.container.appendChild(el));
        if (!this.tooltip) this.initTooltip();
        this.container.appendChild(this.tooltip);

        const width = this.container.clientWidth || 600;
        const height = this.container.clientHeight || 440;

        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x0a0d14);

        this.camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
        this.camera.position.set(24, 18, 28);

        this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        this.renderer.setSize(width, height);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.container.appendChild(this.renderer.domElement);

        if (typeof THREE.OrbitControls !== 'undefined') {
            this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
            this.controls.enableDamping = true;
            this.controls.dampingFactor = 0.05;
        }

        this.scene.add(new THREE.AmbientLight(0xffffff, 0.85));
        const dirLight = new THREE.DirectionalLight(0xffffff, 1.1);
        dirLight.position.set(20, 40, 20);
        this.scene.add(dirLight);

        const gridHelper = new THREE.GridHelper(30, 15, 0x334155, 0x1e293b);
        gridHelper.position.y = -15;
        this.scene.add(gridHelper);

        const boxGeo = new THREE.BoxGeometry(30, 30, 30);
        const boxWire = new THREE.WireframeGeometry(boxGeo);
        this.scene.add(new THREE.LineSegments(boxWire, new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.35 })));

        this.renderPoints();

        this.renderer.domElement.addEventListener('mousemove', (e) => this.onMouseMove(e));
        window.addEventListener('resize', () => this.onResize());
        this.animate();
    }

    renderPoints() {
        this.pointMeshes.forEach(m => this.scene.remove(m));
        this.pointMeshes = [];

        const pts = this.embeddingsByModel[this.currentModel] || [];
        if (pts.length === 0) return;

        // Group by cls_id for distinct InstancedMesh per class
        const byClass = {};
        pts.forEach(p => {
            if (!byClass[p.cls_id]) byClass[p.cls_id] = [];
            byClass[p.cls_id].push(p);
        });

        const geo = new THREE.SphereGeometry(0.32, 10, 10);
        const dummy = new THREE.Object3D();

        Object.entries(byClass).forEach(([clsIdStr, list]) => {
            const clsId = parseInt(clsIdStr, 10);
            const color = this.palette[clsId % this.palette.length];
            const mat = new THREE.MeshStandardMaterial({
                color: color,
                emissive: color,
                emissiveIntensity: 0.2,
                roughness: 0.3,
                transparent: true,
                opacity: 0.88
            });
            const mesh = new THREE.InstancedMesh(geo, mat, list.length);
            list.forEach((p, idx) => {
                dummy.position.set(p.x, p.y, p.z);
                dummy.scale.set(1, 1, 1);
                dummy.updateMatrix();
                mesh.setMatrixAt(idx, dummy.matrix);
            });
            mesh.instanceMatrix.needsUpdate = true;
            this.scene.add(mesh);
            this.pointMeshes.push(mesh);
        });
    }

    switchModel(modelKey) {
        this.currentModel = modelKey;
        this.renderPoints();
    }

    onMouseMove(event) {
        const pts = this.embeddingsByModel[this.currentModel] || [];
        if (pts.length === 0 || !this.renderer) return;

        const rect = this.renderer.domElement.getBoundingClientRect();
        this.mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        this.mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        this.raycaster.setFromCamera(this.mouse, this.camera);
        let hovered = null;
        let minDist = 0.9;

        for (let i = 0; i < pts.length; i++) {
            const p = pts[i];
            const d = this.raycaster.ray.distanceToPoint(new THREE.Vector3(p.x, p.y, p.z));
            if (d < minDist) {
                minDist = d;
                hovered = p;
            }
        }

        if (hovered && this.tooltip) {
            this.tooltip.style.display = 'block';
            this.tooltip.style.left = `${event.clientX - rect.left + 14}px`;
            this.tooltip.style.top = `${event.clientY - rect.top + 10}px`;
            this.tooltip.innerHTML = `
                <div><strong>Sample #${hovered.idx}</strong></div>
                <div>Classe: <strong>${hovered.cls_name}</strong></div>
                <div style="color:#94a3b8;font-size:10px;">(${hovered.x}, ${hovered.y}, ${hovered.z})</div>
            `;
        } else if (this.tooltip) {
            this.tooltip.style.display = 'none';
        }
    }

    onResize() {
        if (!this.container || !this.renderer || !this.camera) return;
        const w = this.container.clientWidth;
        const h = this.container.clientHeight;
        if (w <= 0 || h <= 0) return;
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h);
    }

    animate() {
        this.animId = requestAnimationFrame(() => this.animate());
        if (this.controls) this.controls.update();
        this.renderer.render(this.scene, this.camera);
    }
}
